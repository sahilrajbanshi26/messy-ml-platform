from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import select

from src.database.connection import get_session
from src.database.models import CustomerOutcomeLabel


def persist_customer_outcome(
    customer_id: str,
    churned: int,
    labeled_at: datetime,
    source: str = "outcome_feed",
) -> bool:
    customer_id = customer_id.strip()
    if not customer_id:
        raise ValueError("customer_id must not be empty.")
    if churned not in (0, 1):
        raise ValueError("churned outcome must be 0 or 1.")
    if labeled_at.tzinfo is None:
        labeled_at = labeled_at.replace(tzinfo=UTC)
    labeled_at = labeled_at.astimezone(UTC)

    with get_session() as session:
        existing = session.scalar(
            select(CustomerOutcomeLabel).where(
                CustomerOutcomeLabel.customer_id == customer_id,
                CustomerOutcomeLabel.labeled_at == labeled_at,
            )
        )
        if existing:
            if existing.churned != churned:
                raise ValueError(
                    f"Conflicting label for customer {customer_id!r} at {labeled_at.isoformat()}."
                )
            return False
        session.add(
            CustomerOutcomeLabel(
                customer_id=customer_id,
                churned=churned,
                labeled_at=labeled_at,
                source=source,
            )
        )
    return True
