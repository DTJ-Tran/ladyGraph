"""
Lesson 1e: validity periods (core/validity.py).

DATA CONTEXT: only dates, no text. Quyết định 211 has three:
  published 20/12/2024, effective 01/01/2025, expires 31/12/2026,
  and a replacement document that takes effect 01/06/2026 (earlier than expiry, so it ends the period).
You check "before", "inside", "replaced" and "archived" moments, all in Vietnam time (UTC+7).
"""
from datetime import date, datetime

from ladygraph.core.validity import validity_period, is_valid, next_boundary, DEFAULT_TZ

# Quyết định 211: effective 01/01/2025, expires 31/12/2026, but a Valid replacement takes effect 01/06/2026.
# The period ends at the EARLIER of the two. Dates are Vietnam calendar dates (midnight UTC+7).
period = validity_period(published_at=datetime(2024, 12, 20, tzinfo=DEFAULT_TZ),
                         effective=date(2025, 1, 1), expiry=date(2026, 12, 31),
                         replacement_effective=[date(2026, 6, 1)])
print(period.start, "->", period.end)               # 2025-01-01 00:00+07 -> 2026-06-01 00:00+07 (exclusive)

for label, now in [("before", datetime(2024, 12, 31, 23, 59, tzinfo=DEFAULT_TZ)),
                   ("inside", datetime(2025, 6, 1, tzinfo=DEFAULT_TZ)),
                   ("replaced", datetime(2026, 6, 1, tzinfo=DEFAULT_TZ))]:
    print(label, is_valid(published=True, active=True, period=period, now=now))   # False, True, False

print(is_valid(published=True, active=False, period=period, now=datetime(2025, 6, 1, tzinfo=DEFAULT_TZ)))  # False: archived

# The update runs again at the next instant a document enters or leaves.
print(next_boundary([period], datetime(2025, 6, 1, tzinfo=DEFAULT_TZ)))   # 2026-06-01 00:00+07
