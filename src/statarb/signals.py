"""Trading signals: turning a standardised spread into positions.

Positions are in *spread units*: +1 means long the spread (long the first leg, short the
second), -1 short the spread, 0 flat. A position decided on day t is earned from day t+1
(see ``config``: a signal at t is traded at t+1).
"""

import numpy as np
import pandas as pd

PandasData = pd.Series | pd.DataFrame


def _threshold_path(
    z: np.ndarray, entry: float, exit_: float, stop: float | None, max_hold: int | None
) -> np.ndarray:
    position = np.zeros(len(z))
    state = 0.0
    held = 0
    for t, value in enumerate(z):
        if np.isnan(value):
            state, held = 0.0, 0
        elif state == 0.0:
            # Past the stop the spread has blown out: do not open into it.
            if stop is not None and abs(value) > stop:
                pass
            elif value > entry:
                state, held = -1.0, 1  # spread too high: short it
            elif value < -entry:
                state, held = 1.0, 1  # spread too low: buy it
        else:
            held += 1
            crossed = (state < 0 and value <= exit_) or (state > 0 and value >= -exit_)
            stopped = stop is not None and abs(value) > stop
            timed_out = max_hold is not None and held > max_hold
            if crossed or stopped or timed_out:
                state, held = 0.0, 0  # one transition: close, do not flip the same day
        position[t] = state
    return position


def threshold_positions(
    z: PandasData,
    entry: float = 2.0,
    exit: float = 0.0,
    stop: float | None = None,
    max_hold: int | None = None,
) -> PandasData:
    """Two-state threshold rule with hysteresis (a Schmitt trigger).

    * Flat: open short (-1) when ``z > entry``, open long (+1) when ``z < -entry``.
    * Short: close when ``z <= exit``. Long: close when ``z >= -exit``.
    * Close when ``|z| > stop`` (the spread blew out), and do not open while it is past the stop.
    * Close after ``max_hold`` observations.
    * A missing ``z`` closes the position.

    With ``exit = 0`` a position is closed when the spread crosses its mean. The gap between
    ``entry`` and ``exit`` stops the position flickering on and off around one level. At most
    one transition happens per step, so a position closed on day t can reopen on day t+1 at
    the earliest. Uses only past and present values of ``z``, so it is causal.
    """
    if not 0 <= exit < entry:
        raise ValueError(f"need 0 <= exit < entry, got exit={exit}, entry={entry}")
    if stop is not None and stop <= entry:
        raise ValueError(f"need stop > entry, got stop={stop}, entry={entry}")
    if max_hold is not None and max_hold < 1:
        raise ValueError(f"max_hold must be at least 1, got {max_hold}")
    if isinstance(z, pd.DataFrame):
        return z.apply(lambda col: threshold_positions(col, entry, exit, stop, max_hold))
    values = _threshold_path(np.asarray(z, dtype=float), entry, exit, stop, max_hold)
    return pd.Series(values, index=z.index, name=z.name)


def rolling_zscore(x: PandasData, window: int) -> PandasData:
    """Z-score using the trailing ``window`` observations, including the current one.

    The mean and standard deviation at date t use only x up to t, so the result is causal.
    The first ``window - 1`` values are missing. A column (or the whole series) with no
    variation in the window is missing there rather than infinite.
    """
    if window < 2:
        raise ValueError(f"window must be at least 2, got {window}")
    mu = x.rolling(window, min_periods=window).mean()
    sd = x.rolling(window, min_periods=window).std(ddof=1)
    return (x - mu) / sd.where(sd > 0)
