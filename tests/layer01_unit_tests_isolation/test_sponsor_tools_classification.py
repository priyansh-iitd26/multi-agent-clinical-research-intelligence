from datetime import date

import pytest

from tools.sponsor_tools import (
    _parse_completion_date,
    classify_results_assessment,
)


@pytest.mark.parametrize(
    ("status", "results_posted", "completion_date", "today", "expected"),
    [
        ("COMPLETED", True, None, date(2026, 12, 23), "posted"),
        ("RECRUITING", False, "2020-01-01", date(2026, 12, 23), "ineligible"),
        ("TERMINATED", False, "2020-01-01", date(2026, 12, 23), "ineligible"),
        ("COMPLETED", False, "2026-03-01", date(2026, 12, 23), "pending"),
        ("COMPLETED", False, "2024-03-01", date(2026, 12, 23), "missing"),
        ("COMPLETED", False, "2024", date(2026, 12, 23), "unknown"),
    ],
)
def test_results_assessment_classification(
    status, results_posted, completion_date, today, expected
):
    outcome, _ = classify_results_assessment(
        status=status,
        results_posted=results_posted,
        completion_date=completion_date,
        today=today,
    )
    assert outcome == expected


def test_month_only_completion_date_uses_end_of_month():
    assert _parse_completion_date("2025-12") == date(2025, 12, 31)
    outcome, due_date = classify_results_assessment(
        status="COMPLETED",
        results_posted=False,
        completion_date="2025-12",
        today=date(2026, 12, 23),
    )
    assert outcome == "pending"
    assert due_date == date(2026, 12, 31)


def test_leap_day_deadline_is_clamped_to_february_28():
    outcome, due_date = classify_results_assessment(
        status="COMPLETED",
        results_posted=False,
        completion_date="2024-02-29",
        today=date(2025, 2, 28),
    )
    assert outcome == "missing"
    assert due_date == date(2025, 2, 28)
