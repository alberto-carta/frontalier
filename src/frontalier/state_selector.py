"""Composable selection of fragment eigenstates.

This module is intentionally separate from ``state_builder``: a selector only
needs the diagonalised :class:`~frontalier.fragment_model.FragmentModel` and
the surviving candidate indices.  Material scripts import the rules from here
and pass them to ``StateBuilder.select_states``.

A selector is a callable with signature

    selector(fragment, candidates) -> sequence of 0-based eigenstate indices

where ``candidates`` are the indices still allowed by earlier steps.  The
builder starts with every fragment eigenstate; a :class:`Chain` passes each
selector's result to the next one.  This makes a custom rule a plain function:

    def keep_fe3d(fragment, candidates):
        weights = fragment.character_weights(["Fe 3d"])
        return [i for i in candidates if weights[i] >= 0.4]

    selection = Chain(keep_fe3d, DirectIndex([-5, -4, -3, -2, -1]))

The default is the top five fragment eigenstates
``DirectIndex([-5, -4, -3, -2, -1])``.  Selecting a different number of states
per origin is allowed.
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, Sequence, Tuple

from .atomic_orbitals import matches, parse_orbital_spec
from .fragment_model import FragmentModel

Selector = Callable[[FragmentModel, Sequence[int]], Sequence[int]]


@dataclass(frozen=True)
class DirectIndex:
    """Pick candidates by index; negative indices count from the end."""

    indices: Tuple[int, ...]

    def __post_init__(self):
        if not self.indices:
            raise ValueError("DirectIndex needs at least one index")

    def __call__(self, fragment, candidates):
        candidates = list(candidates)
        selected = []
        for index in self.indices:
            try:
                selected.append(candidates[index])
            except IndexError:
                raise ValueError(
                    f"DirectIndex {self.indices}: index {index} is out of "
                    f"range for {len(candidates)} candidates"
                ) from None
        return selected

    def describe(self) -> Dict[str, Any]:
        return {"method": "direct_index", "indices": list(self.indices)}


@dataclass(frozen=True)
class ByCharacter:
    """Keep candidates whose eigenstate weight on selected shells is high."""

    shells: Tuple[str, ...]
    min_weight: float = 0.4

    def __post_init__(self):
        if not self.shells:
            raise ValueError("ByCharacter needs at least one shell spec")
        if not 0.0 <= self.min_weight <= 1.0:
            raise ValueError("min_weight must lie in [0, 1]")

    def __call__(self, fragment, candidates):
        weights = fragment.character_weights(self.shells)
        return [int(index) for index in candidates
                if weights[int(index)] >= self.min_weight]

    def describe(self) -> Dict[str, Any]:
        return {
            "method": "by_character",
            "shells": list(self.shells),
            "min_weight": self.min_weight,
        }


@dataclass(frozen=True)
class EnergyWindow:
    """Keep candidates with fragment eigenvalues in [emin, emax] (eV)."""

    emin: float
    emax: float

    def __post_init__(self):
        if self.emin > self.emax:
            raise ValueError(f"empty energy window [{self.emin}, {self.emax}]")

    def __call__(self, fragment, candidates):
        return [int(index) for index in candidates
                if self.emin <= fragment.eigenvalues[int(index)] <= self.emax]

    def describe(self) -> Dict[str, Any]:
        return {
            "method": "energy_window",
            "emin_eV": self.emin,
            "emax_eV": self.emax,
        }


class Chain:
    """Apply selectors in order, passing the surviving candidates on."""

    def __init__(self, *selectors: Selector):
        if not selectors:
            raise ValueError("Chain needs at least one selector")
        self.selectors = tuple(selectors)

    def __call__(self, fragment, candidates):
        current = list(candidates)
        for selector in self.selectors:
            current = list(selector(fragment, current))
        return current

    def describe(self) -> Dict[str, Any]:
        return {
            "method": "chain",
            "steps": [describe_selection(selector)
                      for selector in self.selectors],
        }


DEFAULT_SELECTION = DirectIndex((-5, -4, -3, -2, -1))


def describe_selection(selector: Selector) -> Dict[str, Any]:
    """Serializable description of a selector for result metadata."""
    describe = getattr(selector, "describe", None)
    if callable(describe):
        return describe()
    name = getattr(selector, "__name__", type(selector).__name__)
    return {"method": "custom", "callable": str(name)}


def select_fragment_states(selector: Selector, fragment: FragmentModel) -> Tuple[int, ...]:
    """Run ``selector`` on all fragment eigenstates and validate its answer."""
    candidates = tuple(range(fragment.size))
    selected = tuple(int(index) for index in selector(fragment, candidates))
    if not selected:
        raise ValueError(
            f"fragment {fragment.origin}: selection returned no states"
        )
    if len(set(selected)) != len(selected):
        raise ValueError(
            f"fragment {fragment.origin}: selection returned duplicate indices "
            f"{selected}"
        )
    for index in selected:
        if not 0 <= index < fragment.size:
            raise ValueError(
                f"fragment {fragment.origin}: selected index {index} out of "
                f"range for {fragment.size} states"
            )
    return selected
