"""Work out the recent past and the week ahead, hour by hour, for Chronos-3."""

from collections.abc import Mapping

import numpy as np

from custom_components.soular.coordinator.actuals import forecast_clearness
from custom_components.soular.coordinator.backfill import Series
from custom_components.soular.core.geometry import solar_geometry
from custom_components.soular.core.mask import CURTAILMENT_SOC_PCT, outage
from custom_components.soular.core.nwp import weather_from_hourly
from custom_components.soular.core.pipeline import SystemSpec, forecast
from custom_components.soular.core.residual import CONTEXT_HOURS, SECONDS_PER_HOUR, Hours
from custom_components.soular.core.types import TimeGrid
from custom_components.soular.sources.open_meteo import HourlyWeather

# The sun moves little in ten minutes, and this covers five weeks.
STEP_SECONDS = 600
STEPS = SECONDS_PER_HOUR // STEP_SECONDS
# Below this there is no light at all, so the output is known without a reading.
DARK_ELEVATION_DEG = -3.0


def build_hours(
    system: SystemSpec,
    weather: HourlyWeather,
    power_sensors: Mapping[str, str],
    history: Mapping[str, Series],
    soc: Series | None,
    now: int,
) -> tuple[Hours, int]:
    """Return every hour the weather covers, from the start of the context, and the index of the present one.

    ``history`` holds each sensor's hourly means and ``soc`` the battery's hourly
    maxima, by the epoch second each hour starts, or nothing for a site without a
    battery sensor. Blocking.
    """
    present = now - now % SECONDS_PER_HOUR
    covered = weather.times.astype("datetime64[s]").astype(np.int64)
    first = max(present - CONTEXT_HOURS * SECONDS_PER_HOUR, int(covered[0]))
    starts = np.arange(first, int(covered[-1]), SECONDS_PER_HOUR, dtype=np.int64)
    origin = int((present - first) // SECONDS_PER_HOUR)

    offsets = np.arange(STEP_SECONDS // 2, SECONDS_PER_HOUR, STEP_SECONDS)
    times = (starts[:, None] + offsets).reshape(-1).astype("datetime64[s]")
    grid = TimeGrid(times=times, step_seconds=np.full(times.size, float(STEP_SECONDS)))
    series = weather_from_hourly(
        hourly_times=weather.times,
        grid=grid,
        site=system.site,
        ghi=weather.ghi,
        temperature=weather.temperature,
        wind_speed_10m=weather.wind_speed_10m,
        direct_horizontal=weather.direct_horizontal,
        diffuse=weather.diffuse,
    )
    result = forecast(system, grid, series)

    def hourly(values: np.ndarray) -> np.ndarray:
        return values.reshape(-1, STEPS).mean(axis=1)

    names = [entry.name for entry in result.arrays if entry.name in power_sensors]
    physics = np.array([hourly(result.array(name).dc_power_w) for name in names])
    capacity = {array.name: array.dc_capacity_w for array in system.arrays}
    measured = np.full(starts.size, np.nan)
    # A gap in the past weather reads as darkness, which would make any output look like a miss.
    radiation = np.isfinite([weather.ghi, weather.direct_horizontal, weather.diffuse]).all(axis=0)
    # Each is labelled with the end of its hour.
    forecast_known = np.isin(starts + SECONDS_PER_HOUR, covered[radiation])
    for index, start in enumerate(starts[:origin].tolist()):
        readings = [history.get(power_sensors[name], {}).get(start, np.nan) for name in names]
        if (
            forecast_known[index]
            and np.isfinite(readings).all()
            # With no reading the battery may have been full, and the output throttled.
            and (soc is None or soc.get(start, 100.0) < CURTAILMENT_SOC_PCT)
            and not outage(readings, physics[:, index].tolist(), [capacity[name] for name in names])
        ):
            measured[index] = sum(readings)

    hours = Hours(
        starts=starts,
        physics_w=physics.sum(axis=0),
        ghi=hourly(series.ghi),
        dhi=hourly(np.zeros(times.size) if series.dhi is None else series.dhi),
        temperature=hourly(series.temp_air),
        clearness=hourly(forecast_clearness(times, system, series.ghi)),
        dark=hourly(solar_geometry(times, system.site).apparent_elevation) < DARK_ELEVATION_DEG,
        measured_w=measured,
    )
    return hours, origin
