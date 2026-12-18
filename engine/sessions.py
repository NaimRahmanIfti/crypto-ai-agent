"""One exchange calendar for stock bars, freshness checks and paper execution."""
from functools import lru_cache
import time
import pandas as pd
import exchange_calendars as xcals


@lru_cache(maxsize=1)
def nyse():
    return xcals.get_calendar('XNYS', start='1990-01-01', end='2035-12-31')


def bounds(at=None):
    ts = pd.Timestamp(time.time() if at is None else at, unit='s', tz='UTC')
    day = ts.tz_convert('America/New_York').date().isoformat()
    cal = nyse()
    if not cal.is_session(day):
        return None
    return cal.session_open(day).timestamp(), cal.session_close(day).timestamp()


def is_open(at=None):
    at = time.time() if at is None else at
    b = bounds(at)
    return bool(b and b[0] <= at < b[1])


def bar_close(asset, interval, opened):
    from .data import INTERVAL_SECONDS
    if asset != 'stock':
        # Weekly data is right-labelled on Sunday, not left-labelled at week open.
        return opened + (86400 if interval == '1w' else INTERVAL_SECONDS[interval])
    cal = nyse()
    ts = pd.Timestamp(opened, unit='s', tz='UTC')
    day = str(ts.date()) if interval in ('1d', '1w') else str(ts.tz_convert('America/New_York').date())
    session = cal.date_to_session(day, direction='previous')
    end = cal.session_close(session).timestamp()
    return end if interval in ('1d', '1w') else min(end, opened + INTERVAL_SECONDS[interval])


def latest_close(interval, now):
    from .data import INTERVAL_SECONDS
    cal = nyse()
    day = str(pd.Timestamp(now, unit='s', tz='UTC').tz_convert('America/New_York').date())
    if interval == '1w':
        date = pd.Timestamp(day)
        friday = date + pd.Timedelta(days=4-date.weekday())
        session = cal.date_to_session(friday, direction='previous')
        if cal.session_close(session).timestamp() > now:
            session = cal.date_to_session(friday-pd.Timedelta(days=7), direction='previous')
        return cal.session_close(session).timestamp()
    s = cal.date_to_session(day, direction='previous')
    o, c = cal.session_open(s).timestamp(), cal.session_close(s).timestamp()
    if now < o or (interval == '1d' and now < c) or (interval != '1d' and now - o < INTERVAL_SECONDS[interval]):
        s = cal.previous_session(s)
        return cal.session_close(s).timestamp()
    if interval == '1d' or now >= c:
        return c
    step = INTERVAL_SECONDS[interval]
    return o + int((now - o) // step) * step


def next_bar_close(asset, interval, opened):
    """First instant a newer completed candle is due on this trading calendar."""
    from .data import INTERVAL_SECONDS
    step = INTERVAL_SECONDS[interval]
    closed = bar_close(asset, interval, opened)
    if asset != 'stock':
        return closed + step
    cal = nyse()
    day = pd.Timestamp(closed, unit='s', tz='UTC').date().isoformat()
    end = cal.session_close(day).timestamp()
    if closed < end:
        return min(closed + step, end)
    following = cal.next_session(day)
    return min(cal.session_open(following).timestamp() + step, cal.session_close(following).timestamp())
