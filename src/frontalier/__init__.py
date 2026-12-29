"""
frontalier
==========

Tools to read a Quantum ESPRESSO or Wannier90 state source, build local
frontier models from chemical fragments, and write the resulting states and
effective Hamiltonian back to disk.

Design rules
------------
* One module, one job.
* Data in, data out: numerical modules take arrays/dataclasses and return
  arrays/dataclasses; printing belongs to ``reports`` and the drivers.
* 0-based indices inside the library; 1-based indices at file boundaries.
* Conventions are stated in ``atomic_orbitals``, ``projector_io`` and
  ``state_builder``.

Main API
--------
``state_builder``
    ``StateBuilder``, ``StateSource`` and ``StateResult``.
``state_selector``
    ``DirectIndex``, ``ByCharacter``, ``EnergyWindow`` and ``Chain``.
``fragment_model``
    ``FragmentModel``, ``FrontierModel`` and the re-embedding/Loewdin kernels.
``spectral_analysis`` and ``pdos``
    DOS/PDOS/COHP frames and explicit PDOS/COHP group definitions.
``reports``
    Human-readable reports for sources, fragments and frontier models.
"""

from .state_builder import (
    FrontierMetadata,
    ReadMode,
    StateBasis,
    StateBuilder,
    StateResult,
    StateSource,
)
from .state_selector import (
    ByCharacter,
    Chain,
    DirectIndex,
    EnergyWindow,
)

__all__ = [
    "atomic_orbitals",
    "projector_io",
    "wannier90_io",
    "real_space",
    "structure",
    "fragments",
    "fragment_model",
    "spectral",
    "spectral_frames",
    "spectral_analysis",
    "pdos",
    "spatial",
    "formatting",
    "reports",
    "plots",
    "timing",
    "state_builder",
    "state_selector",
    "StateBasis",
    "StateSource",
    "StateResult",
    "StateBuilder",
    "FrontierMetadata",
    "ReadMode",
    "DirectIndex",
    "ByCharacter",
    "EnergyWindow",
    "Chain",
]
