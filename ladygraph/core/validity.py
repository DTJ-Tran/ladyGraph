"""Validity periods: a Document is indexed only while it is in force.

The period runs from the effective date up to, but not including, the earlier
of the expiry date and the effective date of a valid Document that fully
replaces it. Dates are calendar dates in the system's time zone, so a rule
effective on 01/01 starts at local midnight, not at 07:00 UTC.
"""
from dataclasses import dataclass
from datetime import date, datetime, time
from zoneinfo import ZoneInfo

DEFAULT_TZ = ZoneInfo("Asia/Ho_Chi_Minh")


def local_midnight(day: date, tz: ZoneInfo = DEFAULT_TZ) -> datetime:
    return datetime.combine(day, time.min, tzinfo=tz)


@dataclass(frozen=True)
class Period:
    start: datetime
    end: datetime | None            # exclusive; None = until replaced or archived

    def contains(self, now: datetime) -> bool:
        return self.start <= now and (self.end is None or now < self.end)


def validity_period(published_at: datetime, effective: date | None, expiry: date | None,
                    replacement_effective: list[date], tz: ZoneInfo = DEFAULT_TZ) -> Period:
    """`replacement_effective` holds the effective dates of Documents that fully
    replace this one AND are themselves valid; the caller resolves that."""
    start = local_midnight(effective, tz) if effective else published_at
    ends = [local_midnight(d, tz) for d in [expiry, *replacement_effective] if d]
    return Period(start, min(ends) if ends else None)


def is_valid(published: bool, active: bool, period: Period, now: datetime) -> bool:
    return published and active and period.contains(now)


def next_boundary(periods: list[Period], now: datetime) -> datetime | None:
    """The earliest instant after `now` when some Document enters or leaves."""
    upcoming = [t for p in periods for t in (p.start, p.end) if t is not None and t > now]
    return min(upcoming, default=None)
