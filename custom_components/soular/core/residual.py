"""Correct the physics with Chronos-3, from how wrong it has recently been.

The physics knows where the sun is and what shades the panels. What it cannot
know is how the forecast's sky tends to miss, and that has patterns: a hazy
week, mornings that clear late, a spell of storms. Chronos-3 is a pretrained
forecasting network, and it is given exactly that problem. Its series is the
hourly error, measured output less the physics, and beside it, known ahead of
time, are the physics and the weather forecast behind it.

**The error, not the output.** Asked for the output directly, with the physics as
a hint, the network was barely better than the physics alone. Asked for the
error it is right by default, since an error of zero is the physics unchanged.

**Nothing is stored.** Home Assistant keeps hourly statistics for good and
Open-Meteo serves the recent past, so the last weeks are worked out afresh each
time. A restart, a new shading map or a new array has no old state to fight.

**An hour counts only if it says something about the sky.** Hours with a full
battery, a missing reading or an array switched off are left unknown, which the
network handles, rather than shown to it as cloud.

**The same answer says how sure it is.** The network gives a whole range of
possible outputs for every hour, so its tenth and ninetieth percentiles are that
hour's P10 and P90, wide where the sky is in doubt and narrow where it is not.

``docs/backtest-findings.md`` has the measurements.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from custom_components.soular.core.network import LEVELS, Weights, forecast_quantiles
from custom_components.soular.core.types import FloatArray, TimeArray

SECONDS_PER_HOUR = 3600

# Four weeks. Two were clearly worse, and six no better.
CONTEXT_DAYS = 28
CONTEXT_HOURS = CONTEXT_DAYS * 24
# The network does better on an hourly series when each hour is shown to it as four steps.
STEPS_PER_HOUR = 4
# By the eighth day it no longer helps, and its large misses are larger.
MAX_HOURS = 7 * 24
# About three days of daylight. With less the error has no pattern to find.
MIN_LIT_HOURS = 30

# An hour's correction is a multiple of the physics, so it is only worked out
# where there is enough of it to multiply, and never a wild one.
MIN_PHYSICS_FRACTION = 0.01
MAX_FACTOR = 3.0

# Hours do not all go badly at once, so a total is surer than its hours: added up,
# their P10s and P90s reach too far from the expected total. Kept to these shares
# of the distance, about 10% of days fall outside on each side over a year.
TOTAL_LOW_SHARE = 0.9
TOTAL_HIGH_SHARE = 0.7

_EDGES = np.concatenate([[0.0], LEVELS, [1.0]])
# The share of outcomes nearest to each level, which averages the levels into an expected value.
_SHARES = (_EDGES[2:] - _EDGES[:-2]) / (_EDGES[2:] - _EDGES[:-2]).sum()
_LOW, _HIGH = (int(np.abs(LEVELS - level).argmin()) for level in (0.1, 0.9))


@dataclass(frozen=True, slots=True)
class Hours:
    """Consecutive hours, past and ahead: what was forecast for each, and what the past ones produced."""

    # Epoch seconds at the start of each hour.
    starts: NDArray[np.int64]
    physics_w: FloatArray
    ghi: FloatArray
    dhi: FloatArray
    temperature: FloatArray
    clearness: FloatArray
    dark: NDArray[np.bool_]
    # NaN where unknown, as every hour ahead is.
    measured_w: FloatArray


def correct(weights: Weights, hours: Hours, origin: int, capacity_w: float) -> FloatArray | None:
    """Return factors for the physics in each hour from ``origin`` on, or nothing with too little history.

    One row each for the expected output, its P10 and its P90.
    """
    first = max(origin - CONTEXT_HOURS, 0)
    last = min(len(hours.starts), origin + MAX_HOURS)
    known = np.where(hours.dark, 0.0, hours.measured_w)[first:origin]
    if (np.isfinite(known) & ~hours.dark[first:origin]).sum() < MIN_LIT_HOURS or last <= origin:
        return None

    ahead = last - origin
    physics = hours.physics_w[first:last]
    error = np.concatenate([known - physics[: origin - first], np.full(ahead, np.nan)])
    inputs = [values[first:last] for values in (hours.ghi, hours.dhi, hours.temperature, hours.clearness)]
    fine = np.repeat(np.vstack([error, physics, *inputs]), STEPS_PER_HOUR, axis=1)
    past, future = np.split(fine, [(origin - first) * STEPS_PER_HOUR], axis=1)
    levels = forecast_quantiles(weights, past, future).reshape(len(LEVELS), ahead, STEPS_PER_HOUR).mean(axis=2)

    # Each level is a possible output, so each is kept to what the array can do before they are averaged.
    ceiling = max(float(np.nanmax(known)), float(physics.max()))
    possible = np.clip(levels + hours.physics_w[origin:last], 0.0, ceiling)
    outputs = (_SHARES @ possible, possible[_LOW], possible[_HIGH])
    return np.stack([_factors(output, hours.physics_w[origin:last], capacity_w) for output in outputs])


def _factors(output_w: FloatArray, physics_w: FloatArray, capacity_w: float) -> FloatArray:
    """Return output as a multiple of the physics, carried across hours too dim to say."""
    lit = np.flatnonzero(physics_w > MIN_PHYSICS_FRACTION * capacity_w)
    if not lit.size:
        return np.ones(physics_w.size)
    known = np.clip(output_w[lit] / physics_w[lit], 0.0, MAX_FACTOR)
    return np.asarray(np.interp(np.arange(physics_w.size), lit, known), dtype=np.float64)


class Correction:
    """The factors at each instant, from the latest forecast that was made before it.

    What has passed keeps the factors it was last forecast with, so a new
    correction never revises the elapsed part of today.
    """

    def __init__(self) -> None:
        """Start with nothing covered."""
        # Epoch seconds, ascending, and the factors at each, in the rows of
        # ``correct``. In between they run straight.
        self._times = np.empty(0, dtype=np.int64)
        self._factors = np.empty((3, 0))

    def update(self, starts: NDArray[np.int64], factors: FloatArray, now: int) -> None:
        """Take each hour's factors from ``now`` on, which is in the first of the hours."""
        self.stop(now)
        middles = starts + SECONDS_PER_HOUR // 2
        ahead = np.concatenate([[now], middles[middles > now], [int(starts[-1]) + SECONDS_PER_HOUR - 1]])
        # Between the middles of the hours, so the forecast has no steps in it.
        self._times = np.concatenate([self._times, ahead])
        self._factors = np.hstack([self._factors, _between(ahead, middles, factors)])

    def stop(self, now: int) -> None:
        """Forget everything from ``now`` on, and what is over two days old."""
        if not self._times.size or not self._times[0] < now <= self._times[-1] + 1:
            self._times, self._factors = np.empty(0, dtype=np.int64), np.empty((3, 0))
            return
        last = _between(np.array([now - 1]), self._times, self._factors)
        kept = (self._times < now - 1) & (self._times >= now - 48 * SECONDS_PER_HOUR)
        self._times = np.append(self._times[kept], now - 1)
        self._factors = np.hstack([self._factors[:, kept], last])

    def scale(self, times: TimeArray, otherwise: FloatArray) -> FloatArray:
        """Return the factor at each instant, or ``otherwise``'s where there is none."""
        seconds, covered = self._covered(times)
        if not covered.any():
            return otherwise
        return np.where(covered, np.interp(seconds, self._times, self._factors[0]), otherwise)

    def band(
        self, times: TimeArray, low: FloatArray, high: FloatArray, *, total: bool = False
    ) -> tuple[FloatArray, FloatArray]:
        """Return P10 and P90 at each instant as multiples of the forecast, or those given where there is none.

        Each hour's are its own. ``total`` asks instead for the ones to add up
        over a day, which lie nearer to the forecast.
        """
        seconds, covered = self._covered(times)
        if not covered.any():
            return low, high
        expected, poor, good = _between(seconds, self._times, self._factors)
        known = covered & (expected > 0.0)
        expected = np.where(known, expected, 1.0)
        shares = (TOTAL_LOW_SHARE, TOTAL_HIGH_SHARE) if total else (1.0, 1.0)
        # The average can only leave the band where nearly every outcome is the same.
        below = 1.0 - shares[0] * (1.0 - np.minimum(poor / expected, 1.0))
        above = 1.0 + shares[1] * (np.maximum(good / expected, 1.0) - 1.0)
        return np.where(known, below, low), np.where(known, above, high)

    def covers(self, instant: np.datetime64) -> bool:
        """Return whether there are factors for an instant."""
        return bool(self._covered(np.array([instant]))[1][0])

    def _covered(self, times: TimeArray) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
        """Return the instants in epoch seconds, and which of them there are factors for."""
        seconds = times.astype("datetime64[s]").astype(np.int64)
        if not self._times.size:
            return seconds, np.zeros(seconds.size, dtype=np.bool_)
        return seconds, (seconds >= self._times[0]) & (seconds <= self._times[-1])


def _between(at: NDArray[np.int64], times: NDArray[np.int64], rows: FloatArray) -> FloatArray:
    """Interpolate each row."""
    return np.stack([np.interp(at, times, row) for row in rows])
