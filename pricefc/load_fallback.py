"""Stand-in for SMARD's load forecast when it is not published before the auction.

The load of the same weekday last week is a good stand-in only if both days are of the same
kind. On 2027-01-01 the forecast for Saturday 2 January used Boxing Day's load, far too low
for a normal Saturday. So: last week's day if it is the same kind of day, else the latest
day of the same kind in the past four weeks, else last week's day after all.

Checked on SMARD's load forecasts 2021-2026: mean error 1,918 -> 1,521 MW on all days,
7,933 -> 2,178 MW on the 140 days whose kind differs from last week's.
"""

import functools

import pandas as pd

from . import config

LOOKBACK_DAYS = 28


def _easter(year: int) -> pd.Timestamp:
    """Easter Sunday (Gregorian calendar, anonymous algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = divmod(b, 4)
    g = (b - (b + 8) // 25 + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    m = (32 + 2 * e + 2 * i - h - k) % 7
    n = h + m - 7 * ((a + 11 * h + 22 * m) // 451) + 114
    return pd.Timestamp(year, n // 31, n % 31 + 1)


@functools.lru_cache
def holidays(year: int) -> frozenset:
    """Public holidays of all German states."""
    fixed = [(1, 1), (5, 1), (10, 3), (12, 25), (12, 26)]
    return frozenset([pd.Timestamp(year, m, d) for m, d in fixed]
                     + [_easter(year) + pd.Timedelta(days=k) for k in (-2, 1, 39, 50)])


def day_kind(day) -> str:
    """Days with a similar load: holiday or Sunday, Saturday, Monday, Friday, Tuesday to
    Thursday, and working days / Saturdays between Christmas and New Year."""
    day = pd.Timestamp(day)
    wd = day.weekday()
    if day in holidays(day.year) or wd == 6:
        return "holiday"
    if (day.month, day.day) >= (12, 24):
        return "xmas_saturday" if wd == 5 else "xmas_workday"
    return {0: "monday", 4: "friday", 5: "saturday"}.get(wd, "midweek")


def similar_day_load(load: pd.Series, day, hours: pd.DatetimeIndex) -> pd.Series:
    """Load for `hours` (UTC) of local day `day`, taken from an earlier similar day."""
    day = pd.Timestamp(day)

    def of(days_back):
        # By local clock time, so a DST change in between does not shift the profile.
        local = hours.tz_convert(config.TZ).tz_localize(None) - pd.Timedelta(days=days_back)
        utc = local.tz_localize(config.TZ, ambiguous=True, nonexistent="shift_forward").tz_convert("UTC")
        return pd.Series(load.reindex(utc).to_numpy(), index=hours)

    kind = day_kind(day)
    for back in [7, *range(1, LOOKBACK_DAYS + 1)]:
        if day_kind(day - pd.Timedelta(days=back)) == kind:
            s = of(back)
            if s.notna().all():
                return s
    return of(7)
