"""Persistence for sponsor-level metrics with per-study idempotency.

The existing sponsor_profiles table remains the aggregate/read model.
A separate sponsor_study_metrics table stores one row per NCT ID so that
multiple agents can update different metrics for the same study without
counting that study repeatedly.
"""

import asyncio
from functools import lru_cache
from typing import Any, Literal

import asyncpg

from config.settings import settings
from config.logging_config import setup_logging

logger = setup_logging(__name__)
ResultsOutcome = Literal["posted", "missing"]


class SemanticStore:
    def __init__(self) -> None:
        self._pool: asyncpg.Pool | None = None
        self._pool_lock = asyncio.Lock()
        logger.info("SemanticStore initialized!")

    async def _ensure_pool(self) -> None:
        if self._pool is not None:
            return
        # Multiple graph branches can reach SemanticStore concurrently.
        # Serialize lazy pool creation so they do not create duplicate pools.
        async with self._pool_lock:
            if self._pool is not None:
                return
            self._pool = await asyncpg.create_pool(
                host=settings.db_host,
                port=settings.db_port,
                database=settings.db_name,
                user=settings.db_user,
                password=settings.db_password,
                min_size=1,
                max_size=5,
            )
        logger.info("SemanticStore connection pool created!")

    @staticmethod
    async def _ensure_sponsor_profile(
        conn: asyncpg.Connection,
        sponsor: str,
    ) -> None:
        """Create an aggregate profile without counting an unassessed study."""
        await conn.execute(
            """
            INSERT INTO sponsor_profiles (
                sponsor,
                credibility_score,
                total_studies,
                results_posted,
                avg_delay_days,
                broken_promises,
                last_updated
            )
            VALUES ($1, 0.5, 0, 0, 0.0, 0, NOW())
            ON CONFLICT (sponsor) DO NOTHING
            """,
            sponsor,
        )

    @staticmethod
    async def _lock_sponsor_profile(
        conn: asyncpg.Connection,
        sponsor: str,
    ) -> None:
        """Serialize aggregate updates for a sponsor within this transaction."""
        row = await conn.fetchrow(
            "SELECT sponsor FROM sponsor_profiles WHERE sponsor = $1 FOR UPDATE",
            sponsor,
        )
        if row is None:
            raise RuntimeError(f"Sponsor profile was not created for {sponsor!r}")

    @staticmethod
    async def _ensure_study_row(
        conn: asyncpg.Connection,
        sponsor: str,
        nct_id: str,
    ) -> asyncpg.Record:
        """Create/lock a study ledger row; reject sponsor mismatches."""
        await conn.execute(
            """
            INSERT INTO sponsor_study_metrics (nct_id, sponsor)
            VALUES ($1, $2)
            ON CONFLICT (nct_id) DO NOTHING
            """,
            nct_id,
            sponsor,
        )
        row = await conn.fetchrow(
            """
            SELECT sponsor, results_outcome, delay_days, broken_promise
            FROM sponsor_study_metrics
            WHERE nct_id = $1
            FOR UPDATE
            """,
            nct_id,
        )
        if row is None:
            raise RuntimeError(f"Could not load sponsor metric ledger row for {nct_id}")
        if row["sponsor"] != sponsor:
            raise ValueError(
                f"Sponsor mismatch for {nct_id}: ledger has {row['sponsor']!r}, "
                f"but current ClinicalTrials.gov record has {sponsor!r}. "
                "Review this sponsor change before moving historical metrics."
            )
        return row

    @staticmethod
    async def _recalculate_credibility(
        conn: asyncpg.Connection,
        sponsor: str,
    ) -> None:
        """Preserve the project's current credibility formula."""
        await conn.execute(
            """
            UPDATE sponsor_profiles
            SET credibility_score = GREATEST(
                0.0,
                LEAST(
                    1.0,
                    (
                        CASE
                            WHEN total_studies = 0 THEN 0.5
                            ELSE (results_posted::double precision / total_studies) * 0.7
                        END
                    ) - (broken_promises * 0.3)
                )
            ),
            last_updated = NOW()
            WHERE sponsor = $1
            """,
            sponsor,
        )

    async def get_sponsor_profile(self, sponsor: str) -> dict[str, Any] | None:
        await self._ensure_pool()
        assert self._pool is not None

        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT
                    sponsor,
                    credibility_score,
                    total_studies,
                    results_posted,
                    GREATEST(
                        COALESCE(total_studies, 0) - COALESCE(results_posted, 0),
                        0
                    ) AS results_missing,
                    broken_promises,
                    avg_delay_days,
                    last_updated
                FROM sponsor_profiles
                WHERE sponsor = $1
                """,
                sponsor,
            )

        if row is None:
            logger.info("No profile found for sponsor | sponsor=%s", sponsor)
            return None

        return self._profile_dict(row)

    @staticmethod
    def _profile_dict(row: asyncpg.Record) -> dict[str, Any]:
        return {
            "sponsor": row["sponsor"],
            "credibility_score": float(row["credibility_score"] or 0.0),
            # total_studies now means completed studies with an established
            # results outcome (posted or overdue/missing), not every trial seen.
            "total_studies": int(row["total_studies"] or 0),
            "results_posted": int(row["results_posted"] or 0),
            "results_missing": int(row["results_missing"] or 0),
            "broken_promises": int(row["broken_promises"] or 0),
            "avg_delay_days": float(row["avg_delay_days"] or 0.0),
            "last_updated": str(row["last_updated"]),
        }

    async def record_results_assessment(
        self,
        sponsor: str,
        nct_id: str,
        outcome: ResultsOutcome,
    ) -> dict[str, Any]:
        """Record/replace one eligible results outcome exactly once per NCT ID.

        `outcome` must only be supplied by the deterministic eligibility check
        in tools/sponsor_tools.py. Pending, active, terminated, unknown, or
        unparseable studies must not call this method.
        """
        if outcome not in ("posted", "missing"):
            raise ValueError("outcome must be 'posted' or 'missing'")
        if not sponsor.strip() or not nct_id.strip():
            raise ValueError("sponsor and nct_id are required")

        await self._ensure_pool()
        assert self._pool is not None

        async with self._pool.acquire() as conn:
            async with conn.transaction():
                await self._ensure_sponsor_profile(conn, sponsor)
                await self._lock_sponsor_profile(conn, sponsor)
                previous = await self._ensure_study_row(conn, sponsor, nct_id)
                old_outcome = previous["results_outcome"]

                if old_outcome == outcome:
                    return {
                        "updated": False,
                        "reason": "already_recorded",
                        "sponsor": sponsor,
                        "nct_id": nct_id,
                        "results_outcome": outcome,
                    }

                await conn.execute(
                    """
                    UPDATE sponsor_study_metrics
                    SET results_outcome = $2, updated_at = NOW()
                    WHERE nct_id = $1
                    """,
                    nct_id,
                    outcome,
                )

                if old_outcome is None:
                    total_delta = 1
                    posted_delta = 1 if outcome == "posted" else 0
                else:
                    total_delta = 0
                    old_posted = 1 if old_outcome == "posted" else 0
                    new_posted = 1 if outcome == "posted" else 0
                    posted_delta = new_posted - old_posted

                await conn.execute(
                    """
                    UPDATE sponsor_profiles
                    SET total_studies = GREATEST(0, total_studies + $2),
                        results_posted = GREATEST(0, results_posted + $3),
                        last_updated = NOW()
                    WHERE sponsor = $1
                    """,
                    sponsor,
                    total_delta,
                    posted_delta,
                )
                await self._recalculate_credibility(conn, sponsor)

        logger.info(
            "Results assessment recorded | sponsor=%s | nct_id=%s | outcome=%s | "
            "previous=%s",
            sponsor,
            nct_id,
            outcome,
            old_outcome,
        )
        return {
            "updated": True,
            "reason": "recorded" if old_outcome is None else "corrected",
            "sponsor": sponsor,
            "nct_id": nct_id,
            "results_outcome": outcome,
        }

    async def clear_results_assessment(
        self,
        sponsor: str,
        nct_id: str,
    ) -> dict[str, Any]:
        """Remove a prior results-compliance contribution if a study is no longer eligible.

        This handles corrected registry data, such as a study previously marked
        COMPLETED later being changed to a non-completed status or its reporting
        deadline being revised into the future.
        """
        if not sponsor.strip() or not nct_id.strip():
            raise ValueError("sponsor and nct_id are required")

        await self._ensure_pool()
        assert self._pool is not None

        async with self._pool.acquire() as conn:
            async with conn.transaction():
                await self._ensure_sponsor_profile(conn, sponsor)
                await self._lock_sponsor_profile(conn, sponsor)
                row = await conn.fetchrow(
                    """
                    SELECT sponsor, results_outcome
                    FROM sponsor_study_metrics
                    WHERE nct_id = $1
                    FOR UPDATE
                    """,
                    nct_id,
                )
                if row is None or row["results_outcome"] is None:
                    return {
                        "updated": False,
                        "reason": "no_existing_results_assessment",
                        "sponsor": sponsor,
                        "nct_id": nct_id,
                    }
                if row["sponsor"] != sponsor:
                    raise ValueError(
                        f"Sponsor mismatch for {nct_id}: ledger has {row['sponsor']!r}, "
                        f"but current ClinicalTrials.gov record has {sponsor!r}."
                    )

                old_outcome = row["results_outcome"]
                posted_delta = -1 if old_outcome == "posted" else 0

                await conn.execute(
                    """
                    UPDATE sponsor_study_metrics
                    SET results_outcome = NULL, updated_at = NOW()
                    WHERE nct_id = $1
                    """,
                    nct_id,
                )
                await conn.execute(
                    """
                    UPDATE sponsor_profiles
                    SET total_studies = GREATEST(0, total_studies - 1),
                        results_posted = GREATEST(0, results_posted + $2),
                        last_updated = NOW()
                    WHERE sponsor = $1
                    """,
                    sponsor,
                    posted_delta,
                )
                await self._recalculate_credibility(conn, sponsor)

        logger.info(
            "Results assessment cleared | sponsor=%s | nct_id=%s | old_outcome=%s",
            sponsor, nct_id, old_outcome
        )
        return {
            "updated": True,
            "reason": "eligibility_changed",
            "sponsor": sponsor,
            "nct_id": nct_id,
            "previous_outcome": old_outcome,
        }

    async def record_delay_assessment(
        self,
        sponsor: str,
        nct_id: str,
        delay_days: int,
    ) -> dict[str, Any]:
        """Store a study's delay independently of results compliance."""
        if isinstance(delay_days, bool) or delay_days < 0:
            raise ValueError("delay_days must be a non-negative integer")
        if not sponsor.strip() or not nct_id.strip():
            raise ValueError("sponsor and nct_id are required")

        await self._ensure_pool()
        assert self._pool is not None

        async with self._pool.acquire() as conn:
            async with conn.transaction():
                await self._ensure_sponsor_profile(conn, sponsor)
                await self._lock_sponsor_profile(conn, sponsor)
                previous = await self._ensure_study_row(conn, sponsor, nct_id)
                old_delay = previous["delay_days"]

                if old_delay == delay_days:
                    return {
                        "updated": False,
                        "reason": "already_recorded",
                        "sponsor": sponsor,
                        "nct_id": nct_id,
                        "delay_days": delay_days,
                    }

                await conn.execute(
                    """
                    UPDATE sponsor_study_metrics
                    SET delay_days = $2, updated_at = NOW()
                    WHERE nct_id = $1
                    """,
                    nct_id,
                    delay_days,
                )
                average_delay = await conn.fetchval(
                    """
                    SELECT AVG(delay_days)::double precision
                    FROM sponsor_study_metrics
                    WHERE sponsor = $1 AND delay_days IS NOT NULL
                    """,
                    sponsor,
                )
                await conn.execute(
                    """
                    UPDATE sponsor_profiles
                    SET avg_delay_days = $2, last_updated = NOW()
                    WHERE sponsor = $1
                    """,
                    sponsor,
                    float(average_delay or 0.0),
                )

        logger.info(
            "Delay assessment recorded | sponsor=%s | nct_id=%s | delay_days=%s",
            sponsor,
            nct_id,
            delay_days,
        )
        return {
            "updated": True,
            "reason": "recorded" if old_delay is None else "corrected",
            "sponsor": sponsor,
            "nct_id": nct_id,
            "delay_days": delay_days,
            "avg_delay_days": float(average_delay or 0.0),
        }

    async def record_broken_promise(
        self,
        sponsor: str,
        nct_id: str,
    ) -> dict[str, Any]:
        """Record one confirmed outcome-switching event per study."""
        if not sponsor.strip() or not nct_id.strip():
            raise ValueError("sponsor and nct_id are required")

        await self._ensure_pool()
        assert self._pool is not None

        async with self._pool.acquire() as conn:
            async with conn.transaction():
                await self._ensure_sponsor_profile(conn, sponsor)
                await self._lock_sponsor_profile(conn, sponsor)
                previous = await self._ensure_study_row(conn, sponsor, nct_id)
                if previous["broken_promise"]:
                    return {
                        "updated": False,
                        "reason": "already_recorded",
                        "sponsor": sponsor,
                        "nct_id": nct_id,
                    }

                await conn.execute(
                    """
                    UPDATE sponsor_study_metrics
                    SET broken_promise = TRUE, updated_at = NOW()
                    WHERE nct_id = $1
                    """,
                    nct_id,
                )
                await conn.execute(
                    """
                    UPDATE sponsor_profiles
                    SET broken_promises = broken_promises + 1,
                        last_updated = NOW()
                    WHERE sponsor = $1
                    """,
                    sponsor,
                )
                await self._recalculate_credibility(conn, sponsor)

        logger.info(
            "Broken promise recorded | sponsor=%s | nct_id=%s",
            sponsor,
            nct_id,
        )
        return {
            "updated": True,
            "reason": "recorded",
            "sponsor": sponsor,
            "nct_id": nct_id,
        }

    async def get_low_credibility_sponsors(
        self,
        threshold: float = 0.6,
        min_studies: int = 3,
    ) -> list[dict[str, Any]]:
        await self._ensure_pool()
        assert self._pool is not None

        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT
                    sponsor,
                    credibility_score,
                    total_studies,
                    results_posted,
                    GREATEST(
                        COALESCE(total_studies, 0) - COALESCE(results_posted, 0),
                        0
                    ) AS results_missing,
                    broken_promises,
                    avg_delay_days,
                    last_updated
                FROM sponsor_profiles
                WHERE credibility_score < $1
                  AND total_studies >= $2
                ORDER BY credibility_score ASC
                """,
                threshold,
                min_studies,
            )
        return [self._profile_dict(row) for row in rows]

    async def get_all_sponsor_profiles(self, limit: int = 50) -> list[dict[str, Any]]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        await self._ensure_pool()
        assert self._pool is not None

        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT
                    sponsor,
                    credibility_score,
                    total_studies,
                    results_posted,
                    GREATEST(
                        COALESCE(total_studies, 0) - COALESCE(results_posted, 0),
                        0
                    ) AS results_missing,
                    broken_promises,
                    avg_delay_days,
                    last_updated
                FROM sponsor_profiles
                ORDER BY credibility_score ASC
                LIMIT $1
                """,
                limit,
            )
        return [self._profile_dict(row) for row in rows]

    async def sponsor_exists(self, sponsor: str) -> bool:
        await self._ensure_pool()
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            count = await conn.fetchval(
                "SELECT COUNT(*) FROM sponsor_profiles WHERE sponsor = $1",
                sponsor,
            )
        return (count or 0) > 0

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None
            logger.info("SemanticStore connection pool closed!")


@lru_cache(maxsize=1)
def get_semantic_store() -> SemanticStore:
    """Return the shared SemanticStore instance used by tools and agents."""
    return SemanticStore()