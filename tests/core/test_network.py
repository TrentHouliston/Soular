"""The network gives the answers Amazon's own code does."""

from pathlib import Path

import numpy as np
import pytest

from custom_components.soular.core.network import LEVELS, Weights, forecast_quantiles
from custom_components.soular.core.types import FloatArray
from tests.core.tiny_network import write_tiny_network


def series(past: int, future: int, inputs: int) -> tuple[FloatArray, FloatArray]:
    """Return a target and its inputs, with a stretch of each missing."""
    time = np.arange(past + future)
    rows = np.vstack([5 + 2 * np.sin(time / 4), *(20 + number + np.cos(time / 5) for number in range(inputs))])
    rows[0, 3:30] = np.nan
    rows[1:, :25] = np.nan
    rows[0, past:] = np.nan
    return rows[:, :past], rows[:, past:]


@pytest.mark.parametrize(
    ("known", "expected"),
    [
        pytest.param(
            series(70, 20, 1),
            [[-25.79194, -1045.59326], [5.28767, -5.47118], [70.61817, 6.78319]],
            id="gaps-and-an-input",
        ),
        pytest.param(
            series(40, 40, 0), [[-17.77885, 0.34732], [5.85942, 7.09098], [23.10712, 93.78989]], id="long-and-alone"
        ),
    ],
)
def test_it_answers_like_the_original(
    tmp_path: Path, known: tuple[FloatArray, FloatArray], expected: list[list[float]]
) -> None:
    """The expected values are from chronos-forecasting 3.0.0 with the same random weights."""
    path = tmp_path / "tiny.safetensors"
    write_tiny_network(path)
    rows = forecast_quantiles(Weights(path), *known)
    assert rows.shape == (len(LEVELS), known[1].shape[1])
    np.testing.assert_allclose(rows[[0, len(LEVELS) // 2, -1]][:, [0, -1]], expected, rtol=1e-4)
    assert (np.diff(rows, axis=0) >= 0).all()
