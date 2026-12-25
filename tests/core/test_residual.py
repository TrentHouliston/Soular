"""Correcting the physics with Chronos-3: what it is shown, and what is done with the answer."""

from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from custom_components.soular.core.network import LEVELS, Weights
from custom_components.soular.core.residual import (
    CONTEXT_HOURS,
    MAX_FACTOR,
    MAX_HOURS,
    STEPS_PER_HOUR,
    Correction,
    Hours,
    correct,
)
from custom_components.soular.core.types import FloatArray, TimeArray

HOUR = 3600
AHEAD = 48
CAPACITY = 6000.0
ORIGIN = CONTEXT_HOURS + 24
WEIGHTS: Any = Weights  # Never read: the network is replaced in every test here.


def hours(measured: float = 0.8, *, unknown: slice | None = None, ahead: int = AHEAD) -> Hours:
    """Return a month of identical days that produced ``measured`` of the physics, and two days ahead."""
    count = ORIGIN + ahead
    shape = np.clip(np.sin((np.arange(count) % 24 - 6) / 12 * np.pi), 0.0, None)
    shape[shape < 1e-9] = 0.0
    physics = 5000.0 * shape
    output = measured * physics
    output[ORIGIN:] = np.nan
    if unknown is not None:
        output[unknown] = np.nan
    return Hours(
        starts=np.arange(count, dtype=np.int64) * HOUR,
        physics_w=physics,
        ghi=1000.0 * shape,
        dhi=200.0 * shape,
        temperature=np.full(count, 20.0),
        clearness=np.ones(count),
        dark=shape == 0.0,
        measured_w=output,
    )


class Network:
    """Stands in for the network, answering with a fixed error and remembering what it was shown."""

    def __init__(self, error: float | FloatArray) -> None:
        """Answer ``error`` watts at every level and step."""
        self.error = error
        self.past = np.empty(0)
        self.future = np.empty(0)

    def __call__(self, _weights: Weights, past: FloatArray, future: FloatArray) -> FloatArray:
        """Record the question and give the answer."""
        self.past, self.future = past, future
        error = np.asarray(self.error, dtype=float)
        return np.broadcast_to(error, (len(LEVELS), future.shape[1])).copy()


def ask(network: Network, given: Hours, origin: int = ORIGIN) -> FloatArray | None:
    """Correct ``given`` with a stand-in network."""
    with patch("custom_components.soular.core.residual.forecast_quantiles", network):
        return correct(WEIGHTS, given, origin, CAPACITY)


def test_no_expected_error_leaves_the_physics_alone() -> None:
    """The correction is right by default, not something to earn."""
    factors = ask(Network(0.0), hours())
    assert factors is not None
    np.testing.assert_allclose(factors, np.ones((3, AHEAD)))


def test_the_network_is_shown_the_error_and_what_was_forecast() -> None:
    """Its series is measured less physics; the physics and the weather are known ahead, and the error is not."""
    given = hours(0.8)
    network = Network(0.0)
    ask(network, given)
    assert network.past.shape == (6, CONTEXT_HOURS * STEPS_PER_HOUR)
    assert network.future.shape == (6, AHEAD * STEPS_PER_HOUR)
    recent = slice(ORIGIN - CONTEXT_HOURS, ORIGIN)
    np.testing.assert_allclose(network.past[0, ::STEPS_PER_HOUR], -0.2 * given.physics_w[recent], atol=1e-9)
    assert np.isnan(network.future[0]).all()
    assert np.isfinite(network.future[1:]).all()
    np.testing.assert_allclose(network.future[1, ::STEPS_PER_HOUR], given.physics_w[ORIGIN:])


def test_an_expected_shortfall_lowers_the_forecast() -> None:
    """A thousand watts less at a five kilowatt noon is a fifth off."""
    factors = ask(Network(-1000.0), hours())
    assert factors is not None
    assert factors[0, 12] == pytest.approx(0.8)


def test_unknown_hours_stay_unknown_except_at_night() -> None:
    """A curtailed hour is not shown as a zero, and a dark one needs no reading."""
    network = Network(0.0)
    ask(network, hours(unknown=slice(ORIGIN - 24, ORIGIN)))
    last_day = network.past[0, -24 * STEPS_PER_HOUR :: STEPS_PER_HOUR]
    dark = hours().dark[ORIGIN - 24 : ORIGIN]
    np.testing.assert_array_equal(np.isnan(last_day), ~dark)


@pytest.mark.parametrize(
    ("given", "origin"),
    [
        pytest.param(hours(), 24, id="new-install"),
        pytest.param(hours(unknown=slice(0, ORIGIN)), ORIGIN, id="nothing-measured"),
        pytest.param(hours(), ORIGIN + AHEAD, id="nothing-ahead"),
    ],
)
def test_too_little_to_go_on_gives_nothing(given: Hours, origin: int) -> None:
    """Without a few days of daylight the network is not asked."""
    assert ask(Network(0.0), given, origin) is None


def test_it_stops_after_a_week() -> None:
    """Further out it did not help, so those hours are left to the weather correction."""
    factors = ask(Network(0.0), hours(ahead=MAX_HOURS + 48))
    assert factors is not None
    assert factors.shape == (3, MAX_HOURS)


def test_the_output_stays_possible() -> None:
    """However wild the answer, production is never negative nor more than the physics or the past allow."""
    low, high = ask(Network(-1e6), hours()), ask(Network(1e6), hours())
    assert low is not None
    assert high is not None
    assert low.min() == 0.0
    noon = 12
    assert low[0, noon] == 0.0
    assert high[0, noon] == pytest.approx(1.0)
    assert high.max() <= MAX_FACTOR


def test_the_range_of_answers_is_the_band() -> None:
    """The tenth and ninetieth percentiles are the P10 and P90, either side of the average."""
    factors = ask(Network(-2000.0 * (1.0 - LEVELS[:, None])), hours())
    assert factors is not None
    np.testing.assert_allclose(factors[:, 12], [0.8, 0.64, 0.96], atol=0.005)


def rows(expected: Any, low: float = 0.5, high: float = 1.4) -> FloatArray:
    """Return factors whose P10 and P90 are these multiples of the expected ones."""
    middle = np.asarray(expected, dtype=float)
    return np.stack([middle, middle * low, middle * high])


def at(*clock: float) -> TimeArray:
    """Return instants at these hours past the epoch."""
    return (np.array(clock) * HOUR).astype("datetime64[s]")


def test_a_correction_is_smooth_and_only_covers_its_hours() -> None:
    """It runs between the middles of the hours, and other times keep what they would have had."""
    correction = Correction()
    correction.update(np.array([10, 11], dtype=np.int64) * HOUR, rows([1.0, 0.5]), 10 * HOUR)
    np.testing.assert_allclose(
        correction.scale(at(9.5, 10.5, 11.0, 11.5, 12.5), np.full(5, 0.9)), [0.9, 1.0, 0.75, 0.5, 0.9]
    )


@pytest.mark.parametrize("now", [pytest.param(2.0, id="on-the-hour"), pytest.param(2.4, id="within-an-hour")])
def test_what_has_passed_is_never_revised(now: float) -> None:
    """A new correction applies from now on, and leaves every moment before that exactly as it was."""
    correction = Correction()
    correction.update(np.arange(0, 6, dtype=np.int64) * HOUR, rows(np.linspace(0.4, 0.9, 6)), 0)
    passed, ahead = at(*np.arange(0.0, now, 0.05).tolist()), at(now, 3.0, 5.0, 7.5)
    before = correction.scale(passed, np.ones(passed.size))
    correction.update(np.arange(2, 8, dtype=np.int64) * HOUR, rows(np.full(6, 0.2)), int(now * HOUR))
    np.testing.assert_allclose(correction.scale(passed, np.ones(passed.size)), before, atol=1e-9)
    np.testing.assert_allclose(correction.scale(ahead, np.ones(ahead.size)), np.full(ahead.size, 0.2))


def test_stopping_leaves_the_past_and_nothing_ahead() -> None:
    """An outdated correction still says how today went so far."""
    correction = Correction()
    correction.update(np.arange(0, 6, dtype=np.int64) * HOUR, rows(np.full(6, 0.5)), 0)
    correction.stop(2 * HOUR)
    np.testing.assert_allclose(correction.scale(at(1.0, 1.9, 2.0, 4.0), np.ones(4)), [0.5, 0.5, 1.0, 1.0])
    correction.stop(5 * HOUR)
    np.testing.assert_allclose(correction.scale(at(1.0), np.ones(1)), [1.0])


def test_the_band_is_a_multiple_of_the_forecast_where_there_is_one() -> None:
    """Each hour has its own, a total lies nearer to the forecast, and other times keep what they had."""
    correction = Correction()
    given = np.full(3, 0.7), np.full(3, 1.2)
    times = at(1.0, 3.0, 9.0)
    np.testing.assert_allclose(correction.band(times, *given), given)
    correction.update(np.arange(0, 6, dtype=np.int64) * HOUR, rows(np.full(6, 0.8)), 0)
    low, high = correction.band(times, *given)
    np.testing.assert_allclose(low, [0.5, 0.5, 0.7])
    np.testing.assert_allclose(high, [1.4, 1.4, 1.2])
    low, high = correction.band(times, *given, total=True)
    np.testing.assert_allclose(low, [0.55, 0.55, 0.7])
    np.testing.assert_allclose(high, [1.28, 1.28, 1.2])
    assert correction.covers(times[1])
    assert not correction.covers(times[2])


def test_the_band_never_crosses_the_forecast() -> None:
    """Even where nothing is expected, or the average lies outside the percentiles."""
    correction = Correction()
    crossed = np.array([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.2, 1.2], [0.0, 0.0, 0.9, 0.9]])
    correction.update(np.arange(0, 4, dtype=np.int64) * HOUR, crossed, 0)
    low, high = correction.band(at(0.5, 3.5), np.full(2, 0.7), np.full(2, 1.2))
    np.testing.assert_allclose(low, [0.7, 1.0])
    np.testing.assert_allclose(high, [1.2, 1.0])
