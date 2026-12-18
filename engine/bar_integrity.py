"""Validate complete OHLCV windows without filling missing market observations."""
import numpy as np
import pandas as pd


def contiguous_history(frame, instrument, now):
    from .data import DataError, INTERVAL_SECONDS, _finish, freshness
    from .sessions import nyse

    asset, interval = instrument.asset_class, instrument.interval
    step = INTERVAL_SECONDS[interval]
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None or frame.index.hasnans:
        raise DataError("Missing or ambiguous candle timestamps")
    frame = _finish(frame.tz_convert("UTC"))
    if not len(frame):
        raise DataError("Empty history")
    ts = frame.index.as_unit("s").asi8
    if not (frame.index == frame.index.floor("s")).all():
        raise DataError("Fractional candle boundary")
    if asset == "crypto":
        if (ts % step).any():
            raise DataError("Misaligned crypto candles")
        ordinal = ts // step
        ends = ts + step
    else:
        # Count positions on the exchange calendar, skipping holidays and short sessions.
        schedule = nyse().schedule
        days = frame.index.normalize().tz_localize(None)
        positions = schedule.index.get_indexer(days)
        if (positions < 0).any():
            raise DataError("Candle outside the supported US trading calendar")
        opens = schedule.open.array.as_unit("s").asi8
        closes = schedule.close.array.as_unit("s").asi8
        ends = closes[positions]
        if interval == "1d":
            if (ts % 86400).any():
                raise DataError("Expected UTC stock session date")
            ordinal = positions
        else:
            offset = ts - opens[positions]
            if (offset < 0).any() or (ts >= ends).any() or (offset % step).any():
                raise DataError("Candle outside regular US session grid")
            per_day = (closes - opens + step - 1) // step
            ordinal = (per_day.cumsum() - per_day)[positions] + offset // step
            ends = np.minimum(ts + step, ends)
    if ends[-1] > now or not freshness(asset, interval, ts[-1], now)["fresh"]:
        raise DataError("Latest closed candle unavailable")
    breaks = np.flatnonzero(np.diff(ordinal) != 1)
    if len(breaks):
        # A partial older window can be safely discarded. Never bridge a gap.
        cut = int(breaks[-1]) + 1
        frame = frame.iloc[cut:]
        frame.attrs["discarded_before_gap"] = cut
    if len(frame) < 300:
        raise DataError(f"Only {len(frame)} contiguous closed candles")
    return frame
