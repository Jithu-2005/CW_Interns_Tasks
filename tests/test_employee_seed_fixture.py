"""Read-only validation of the supplied employee seed fixture."""

from pathlib import Path

from scripts.seed_employees import load_employee_fixture


def test_employee_fixture_has_expected_shape_without_extra_records() -> None:
    fixture_path = Path(__file__).resolve().parents[1] / "task_data" / "employees.json"

    employees = load_employee_fixture(fixture_path)

    assert len(employees) == 5
    assert len({employee.employee_id for employee in employees}) == 5
    assert all(
        set(employee.balances.model_dump()) == {"annual", "sick", "casual"}
        for employee in employees
    )
