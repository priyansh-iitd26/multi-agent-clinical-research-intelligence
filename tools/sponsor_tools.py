"""Purpose-specific, study-aware sponsor metric updates.

These functions deliberately separate results compliance, delay, and outcome
switching. Each update resolves the sponsor from the authoritative NCT record;
callers do not supply a sponsor name or a guessed results-posted boolean.
"""

import calendar
import json
import re
from datetime import date, datetime, UTC
from typing import Any

from langchain_core.tools import tool

from config.logging_config import setup_logging
from ingestion.clinical_trials_client import ClinicalTrialsClient
from ingestion.document_parser import DocumentParser, ParsedStudy
from memory.semantic_store import get_semantic_store

logger = setup_logging(__name__)
_parser = DocumentParser()
_semantic_store = get_semantic_store()


def _parse_completion_date(value: str | None) -> date | None:
    """Parse ClinicalTrials.gov YYYY-MM-DD or YYYY-MM date precision.

    Month-only values are interpreted as the final day of that month. This is
    deliberately conservative: a study is not classified as overdue earlier
    than its reported completion month has fully elapsed.
    """
    if not value:
        return None

    value = value.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        try:
            return date.fromisoformat(value)
        except ValueError:
            return None

    if re.fullmatch(r"\d{4}-\d{2}", value):
        try:
            year, month = (int(part) for part in value.split("-"))
            return date(year, month, calendar.monthrange(year, month)[1])
        except ValueError:
            return None

    # A year-only date is too imprecise to establish a 12-month deadline.
    return None


def _add_one_year(value: date) -> date:
    """Add 12 calendar months, clamping leap-day to February 28 if needed."""
    try:
        return value.replace(year=value.year + 1)
    except ValueError:
        return value.replace(year=value.year + 1, day=28)


def classify_results_assessment(
    *,
    status: str,
    results_posted: bool,
    completion_date: str | None,
    today: date | None = None,
) -> tuple[str, date | None]:
    """Return ('posted'|'missing'|'pending'|'ineligible'|'unknown', due_date).

    Project rule: only COMPLETED studies are assessed. A completed study with
    posted results is compliant. A completed study without results is counted
    as missing only after 12 months from the reported primary completion date.
    Other statuses and insufficient date information are not counted.
    """
    status = (status or "UNKNOWN").strip().upper()
    today = today or datetime.now(UTC).date()

    if status != "COMPLETED":
        return "ineligible", None

    if results_posted:
        return "posted", None

    completed_on = _parse_completion_date(completion_date)
    if completed_on is None:
        return "unknown", None

    due_date = _add_one_year(completed_on)
    if today >= due_date:
        return "missing", due_date

    return "pending", due_date


async def _fetch_parsed_study(nct_id: str) -> ParsedStudy | None:
    if not nct_id or not nct_id.strip():
        raise ValueError("nct_id is required")

    async with ClinicalTrialsClient() as client:
        raw_study = await client.fetch_study(nct_id=nct_id.strip())

    if raw_study is None:
        return None
    return _parser.parse_study(raw_study_dict=raw_study)


def _valid_sponsor(study: ParsedStudy) -> bool:
    return bool(study.sponsor and study.sponsor.strip() and
                study.sponsor.strip().lower() != "unknown sponsor")


@tool
async def update_sponsor_results_profile(nct_id: str) -> str:
    """Assess and record results compliance for one NCT ID.

    Call this for a study after checking its current ClinicalTrials.gov record.
    The tool fetches the record itself and determines whether it is eligible.
    Only COMPLETED studies are included. A completed study with posted results
    is recorded as posted; one without results is recorded as missing only
    after the project's 12-month reporting window has elapsed. Recruiting,
    active, terminated, unknown, pending, and unparseable studies do not change
    results-compliance counters.

    Args:
        nct_id: The ClinicalTrials.gov identifier, e.g. NCT00419302.

    Returns:
        JSON with whether a sponsor metric was updated and why.
    """
    try:
        study = await _fetch_parsed_study(nct_id)
        if study is None:
            return json.dumps({
                "updated": False,
                "reason": "study_not_found_or_not_parseable",
                "nct_id": nct_id,
            })
        if not _valid_sponsor(study):
            return json.dumps({
                "updated": False,
                "reason": "sponsor_unavailable",
                "nct_id": study.nct_id,
            })

        outcome, due_date = classify_results_assessment(
            status=study.status,
            results_posted=study.results_posted,
            completion_date=study.completion_date,
        )

        if outcome in ("ineligible", "pending", "unknown"):
            reason = {
                "ineligible": f"study_status_{study.status or 'UNKNOWN'}",
                "pending": "12_month_reporting_window_not_elapsed",
                "unknown": "completion_date_missing_or_unparseable",
            }[outcome]

            # If registry data changes after a prior assessment, remove a stale
            # posted/missing contribution when the study is now ineligible or
            # its 12-month reporting deadline has not yet elapsed. For an
            # unparseable completion date, retain the previous assessment rather
            # than treating missing data as proof that it is ineligible.
            cleared = None
            if outcome in ("ineligible", "pending"):
                cleared = await _semantic_store.clear_results_assessment(
                    sponsor=study.sponsor,
                    nct_id=study.nct_id,
                )

            return json.dumps({
                "updated": bool(cleared and cleared.get("updated")),
                "reason": reason,
                "nct_id": study.nct_id,
                "sponsor": study.sponsor,
                "status": study.status,
                "results_posted": study.results_posted,
                "reporting_due_date": due_date.isoformat() if due_date else None,
                "previous_assessment_cleared": cleared,
            }, default=str)

        result = await _semantic_store.record_results_assessment(
            sponsor=study.sponsor,
            nct_id=study.nct_id,
            outcome=outcome,  # type: ignore[arg-type]
        )
        result.update({
            "status": study.status,
            "completion_date": study.completion_date,
            "reporting_due_date": due_date.isoformat() if due_date else None,
        })
        return json.dumps(result, default=str)

    except Exception as exc:
        logger.exception("update_sponsor_results_profile failed | nct_id=%s", nct_id)
        return json.dumps({
            "updated": False,
            "reason": "update_failed",
            "nct_id": nct_id,
            "error": str(exc),
        })


@tool
async def update_sponsor_delay_profile(nct_id: str, delay_days: int) -> str:
    """Record only the delay metric for one study; never changes results counts.

    Call only after the Timeline Agent has established a delay from study
    evidence. The sponsor name is taken from the live ClinicalTrials.gov
    record, not supplied by the model. Terminated/withdrawn/unknown records
    and records without a usable completion date are rejected.

    Args:
        nct_id: ClinicalTrials.gov identifier.
        delay_days: Number of days delayed, as established by the investigation.
    """
    try:
        if isinstance(delay_days, bool) or not isinstance(delay_days, int) or delay_days <= 0:
            raise ValueError("delay_days must be a positive integer")

        study = await _fetch_parsed_study(nct_id)
        if study is None:
            return json.dumps({"updated": False, "reason": "study_not_found_or_not_parseable", "nct_id": nct_id})
        if not _valid_sponsor(study):
            return json.dumps({"updated": False, "reason": "sponsor_unavailable", "nct_id": study.nct_id})

        status = (study.status or "UNKNOWN").strip().upper()
        if status in {"TERMINATED", "WITHDRAWN", "UNKNOWN"}:
            return json.dumps({
                "updated": False,
                "reason": f"study_status_{status}",
                "nct_id": study.nct_id,
                "sponsor": study.sponsor,
            })
        if _parse_completion_date(study.completion_date) is None:
            return json.dumps({
                "updated": False,
                "reason": "completion_date_missing_or_unparseable",
                "nct_id": study.nct_id,
                "sponsor": study.sponsor,
            })

        result = await _semantic_store.record_delay_assessment(
            sponsor=study.sponsor,
            nct_id=study.nct_id,
            delay_days=delay_days,
        )
        return json.dumps(result, default=str)

    except Exception as exc:
        logger.exception("update_sponsor_delay_profile failed | nct_id=%s", nct_id)
        return json.dumps({
            "updated": False,
            "reason": "update_failed",
            "nct_id": nct_id,
            "error": str(exc),
        })


async def record_broken_promise_for_study(nct_id: str) -> dict[str, Any]:
    """Record one parsed, confirmed broken-promise signal for its NCT ID.

    This is intentionally a regular Python function, not an LLM-callable tool.
    broken_promises_agent invokes it only after parsing a completed final answer
    containing a valid broken_promise signal.
    """
    study = await _fetch_parsed_study(nct_id)
    if study is None:
        raise ValueError(f"Study {nct_id} was not found or could not be parsed")
    if not _valid_sponsor(study):
        raise ValueError(f"Sponsor is unavailable for study {nct_id}")
    return await _semantic_store.record_broken_promise(
        sponsor=study.sponsor,
        nct_id=study.nct_id,
    )
