"""German public holidays as a 0..1 score per local date (share of Germany that is off).

National holidays count 1. Regional ones count the population share of the states
that observe them. Christmas Eve and New Year's Eve, when most businesses close,
count 0.5. No external package: the dates follow from Easter.
"""

import datetime as dt
from functools import lru_cache

# Population shares (2023) of the states observing each regional holiday.
EPIPHANY = 0.33       # BW, BY, ST
CORPUS_CHRISTI = 0.57  # BW, BY, HE, NW, RP, SL
REFORMATION = 0.20    # BB, HB, HH, MV, NI, SN, ST, SH, TH (from 2018)
ALL_SAINTS = 0.50     # BW, BY, NW, RP, SL
WOMENS_DAY = 0.04     # BE (from 2019), MV (from 2023)


def easter(year: int) -> dt.date:
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = (h + l - 7 * m + 114) % 31 + 1
    return dt.date(year, month, day)


@lru_cache(maxsize=None)
def year_scores(year: int) -> dict:
    e = easter(year)
    d = lambda m, day: dt.date(year, m, day)
    off = lambda n: e + dt.timedelta(days=n)
    s = {d(1, 1): 1, off(-2): 1, off(1): 1, d(5, 1): 1, off(39): 1, off(50): 1,
         d(10, 3): 1, d(12, 25): 1, d(12, 26): 1,
         d(1, 6): EPIPHANY, off(60): CORPUS_CHRISTI, d(11, 1): ALL_SAINTS,
         d(12, 24): 0.5, d(12, 31): 0.5}
    s[d(10, 31)] = 1 if year == 2017 else REFORMATION
    if year >= 2019:
        s[d(3, 8)] = WOMENS_DAY
    return s


def score(day: dt.date) -> float:
    return year_scores(day.year).get(day, 0.0)
