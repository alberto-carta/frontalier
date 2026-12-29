"""Integration tests for reports.report_fragment selection display."""

from frontalier import reports


def test_report_fragment_marks_and_lists_selected_states(material, capsys):
    """The fragment report should show which eigenstates the rule selected."""
    fragment = material.fragments[0]
    selected = material.selected[0]
    unselected = next(
        index for index in range(fragment.size) if index not in selected)

    reports.report_fragment(
        fragment, show_hamiltonian=False, selected=selected)
    output = capsys.readouterr().out

    assert "states respecting selection rules" in output
    assert "sel" in output

    # Every selected row is flagged in the full eigenstate table.
    marked = [line for line in output.splitlines()
              if line.rstrip().endswith("*")]
    assert len(marked) == len(selected)

    # The dedicated section lists the selected rows and nothing else.
    section = output.split("states respecting selection rules", 1)[1]
    for index in selected:
        assert f"    {index + 1:3d} " in section
    assert f"    {unselected + 1:3d} " not in section
