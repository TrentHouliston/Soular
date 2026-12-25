"""Fetch weather, run the model, and hold the result.

One timer drives two cadences. The weather model is refetched every half hour,
because Open-Meteo publishes new runs hourly at best and polling faster only
burns quota. The forecast itself is recomputed every five minutes regardless,
because the sun keeps moving even when the weather does not -- and on a shaded
site the sun's position is most of what changes minute to minute.
"""

from dataclasses import replace
from datetime import datetime, timedelta
import logging

from homeassistant.core import HomeAssistant
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator, UpdateFailed
from homeassistant.util import dt as dt_util
import numpy as np

from custom_components.soular.const import DOMAIN, RECOMPUTE_INTERVAL, UPDATE_INTERVAL
from custom_components.soular.coordinator.actuals import forecast_clearness, read_percentage, read_power
from custom_components.soular.coordinator.backfill import (
    BACKFILL_DAYS,
    Series,
    async_read_history,
    backfill_window,
    replay,
)
from custom_components.soular.coordinator.hours import build_hours
from custom_components.soular.core.band import BAND_LEADS, BandTracker, Bounds, hourly_snapshot, scale_by_day
from custom_components.soular.core.mask import CURTAILMENT_SOC_PCT, outage
from custom_components.soular.core.network import Weights
from custom_components.soular.core.nwp import weather_from_hourly
from custom_components.soular.core.pipeline import (
    Band,
    ForecastResult,
    SystemSpec,
    build_time_grid,
    forecast,
    scaled_ac,
)
from custom_components.soular.core.residual import CONTEXT_DAYS, SECONDS_PER_HOUR, Correction, correct
from custom_components.soular.core.types import FloatArray
from custom_components.soular.core.weather_bias import WeatherBias
from custom_components.soular.model import ModelDownloadError, async_ensure_model, model_path
from custom_components.soular.sources.open_meteo import PAST_DAYS, HourlyWeather, OpenMeteoError, fetch

_LOGGER = logging.getLogger(__name__)

# Past this, a cached forecast is describing weather that has moved on. Entities
# go unavailable rather than quietly serving a stale number, because a battery
# optimiser acting on yesterday's sky is worse than one that knows it is blind.
MAX_WEATHER_AGE = timedelta(hours=6)

# How long to serve Chronos-3's last correction when a new one fails. After this
# the sky it was made for has moved on, and the weather correction takes over.
MAX_CORRECTION_AGE = timedelta(hours=3)
DOWNLOAD_RETRY = timedelta(hours=1)
# The recorder adds up an hour a few seconds after it ends. Past this many
# minutes, an hour that is still missing is not coming.
STATISTICS_MINUTES = 10


class SoularCoordinator(DataUpdateCoordinator[ForecastResult]):
    """Keeps a current forecast for one site."""

    def __init__(
        self,
        hass: HomeAssistant,
        name: str,
        system: SystemSpec,
        power_sensors: dict[str, str] | None = None,
        soc_sensor: str | None = None,
        weather_bias: WeatherBias | None = None,
        band: BandTracker | None = None,
        *,
        chronos: bool = False,
    ) -> None:
        """Set up the coordinator for a configured system."""
        super().__init__(hass, _LOGGER, name=f"{DOMAIN} {name}", update_interval=RECOMPUTE_INTERVAL)
        self.system = system
        self.power_sensors = power_sensors or {}
        self.soc_sensor = soc_sensor
        self.weather_bias = weather_bias or WeatherBias()
        # The year's fit, if the shading map carries one; the same in every grid from one file.
        self.weather_bias.prior = next(
            (grid.weather_prior for grid in system.shading.values() if grid.weather_prior is not None), None
        )
        self.band = band or BandTracker()
        self._bounds: tuple[Bounds, ...] = self.band.bounds(dt_util.now().date().toordinal())
        self._weather: HourlyWeather | None = None
        self._weather_at: datetime | None = None
        self._weather_error: str | None = None
        self._backfilled = False
        self._scale_now = 1.0
        # Chronos-3 learns from measured output, so without any it has nothing to do.
        self.chronos = chronos
        self.chronos_status = "waiting" if chronos and self.power_sensors else "no power sensors" if chronos else "off"
        self.chronos_at: datetime | None = None
        self._correction = Correction()
        self._corrected_for: tuple[datetime | None, int] | None = None
        self._download_after: datetime | None = None

    @property
    def weather_fetched_at(self) -> datetime | None:
        """When the underlying forecast was last successfully retrieved."""
        return self._weather_at

    @property
    def band_bounds(self) -> tuple[Bounds, ...]:
        """The P10/P90 band from the site's daily record, for today and each day after, as ratios to the forecast."""
        return self._bounds

    @property
    def weather_correction_now(self) -> float:
        """The weather correction applied to the present instant, as a multiplier."""
        return self._scale_now

    @property
    def weather_error(self) -> str | None:
        """The last weather fetch failure, if the most recent attempt failed."""
        return self._weather_error

    async def _async_update_data(self) -> ForecastResult:
        """Refresh weather if it is due, then recompute the forecast."""
        await self._refresh_weather()

        weather = self._weather
        if weather is None:
            msg = self._weather_error or "no weather has been retrieved yet"
            raise UpdateFailed(msg)

        age = dt_util.utcnow() - (self._weather_at or dt_util.utcnow())
        if age > MAX_WEATHER_AGE:
            msg = (
                f"weather is {age.total_seconds() / 3600:.1f} hours old; {self._weather_error or 'source unavailable'}"
            )
            raise UpdateFailed(msg)

        if not self._backfilled:
            self._backfilled = True
            await self._async_backfill()

        if self.chronos and self.power_sensors:
            await self._async_refresh_correction(weather)

        # Read measured output before recomputing, so the correction applied to
        # this forecast reflects everything known up to now and nothing after.
        measured = {name: read_power(self.hass, entity) for name, entity in self.power_sensors.items()}
        soc = read_percentage(self.hass, self.soc_sensor)

        # numpy and pvlib over a few hundred timesteps: milliseconds, but it is
        # still CPU work and belongs off the event loop.
        return await self.hass.async_add_executor_job(self._compute, weather, measured, soc)

    async def _refresh_weather(self) -> None:
        """Fetch new weather when the cached copy is due for replacement."""
        now = dt_util.utcnow()
        if self._weather is not None and self._weather_at is not None and now - self._weather_at < UPDATE_INTERVAL:
            return

        session = async_get_clientsession(self.hass)
        try:
            self._weather = await fetch(
                session,
                self.system.site.latitude,
                self.system.site.longitude,
                past_days=CONTEXT_DAYS + 1 if self.chronos else PAST_DAYS,
            )
        except OpenMeteoError as err:
            # Keep serving the cached forecast. A dropped request is common and a
            # half-hour-old sky is far better than no forecast at all; the age
            # check above is what eventually gives up.
            self._weather_error = str(err)
            if self._weather is None:
                raise UpdateFailed(str(err)) from err
            _LOGGER.debug("Keeping cached weather: %s", err)
        else:
            self._weather_at = now
            self._weather_error = None

    async def _async_backfill(self) -> None:
        """Catch an empty weather correction up from the recorder, once.

        A head start, never a requirement: any failure leaves the correction to
        learn from live output as it would have anyway.
        """
        if self.weather_bias.day_count or not self.power_sensors:
            return
        try:
            start, end = backfill_window(dt_util.utcnow())
            entities = set(self.power_sensors.values()) | ({self.soc_sensor} if self.soc_sensor else set())
            history = await async_read_history(self.hass, entities, start, end)
            if not all(history.get(entity) for entity in self.power_sensors.values()):
                return
            weather = await fetch(
                async_get_clientsession(self.hass),
                self.system.site.latitude,
                self.system.site.longitude,
                past_days=BACKFILL_DAYS + 1,
                forecast_days=1,
            )
            soc = history.get(self.soc_sensor) if self.soc_sensor else None
            counted = await self.hass.async_add_executor_job(
                replay, self.weather_bias, self.system, weather, self.power_sensors, history, soc, _local_day
            )
        except Exception:  # a failed head start must not fail setup
            _LOGGER.warning("Could not learn from recorded history; learning from live output only", exc_info=True)
            return
        _LOGGER.info("Learned the weather correction from %d recorded instants", counted)

    async def _async_refresh_correction(self, weather: HourlyWeather) -> None:
        """Run Chronos-3 when there is new weather or another hour to learn from.

        Never a requirement: with no model yet, too little history or a failure,
        the forecast is corrected by the weather correction as it would be without.
        """
        now = dt_util.utcnow()
        hour = int(now.timestamp()) // SECONDS_PER_HOUR
        if self.chronos_at is not None and now - self.chronos_at > MAX_CORRECTION_AGE:
            self._correction.stop(_present_step(now))
            self.chronos_at = None
        if self._corrected_for == (self._weather_at, hour):
            return
        if not await self.hass.async_add_executor_job(model_path(self.hass).exists):
            self._download_model(now)
            return
        try:
            start = now - timedelta(days=CONTEXT_DAYS, hours=1)
            sensors = set(self.power_sensors.values())
            history = await async_read_history(self.hass, sensors, start, now, period="hour")
            soc = None
            if self.soc_sensor:
                levels = await async_read_history(self.hass, {self.soc_sensor}, start, now, period="hour", value="max")
                soc = levels.get(self.soc_sensor, {})
            working = await self.hass.async_add_executor_job(
                self._run_chronos, weather, history, soc, _present_step(now)
            )
        except Exception as err:  # a failed correction must not cost the forecast
            if not self.chronos_status.startswith("failed"):
                _LOGGER.warning("Chronos-3 could not correct the forecast", exc_info=True)
            self.chronos_status = f"failed: {err or type(err).__name__}"
            return
        self.chronos_status = "working" if working else "too little history"
        if working:
            self.chronos_at = now
        previous = (hour - 1) * SECONDS_PER_HOUR
        if now.minute >= STATISTICS_MINUTES or all(previous in history.get(sensor, {}) for sensor in sensors):
            self._corrected_for = (self._weather_at, hour)

    def _run_chronos(self, weather: HourlyWeather, history: dict[str, Series], soc: Series | None, now: int) -> bool:
        """Work out the correction for the present hour and those after it. Blocking."""
        hours, origin = build_hours(self.system, weather, self.power_sensors, history, soc, now)
        capacity = sum(array.dc_capacity_w for array in self.system.arrays if array.name in self.power_sensors)
        factors = correct(Weights(model_path(self.hass)), hours, origin, capacity)
        if factors is None:
            return False
        self._correction.update(hours.starts[origin : origin + factors.shape[1]], factors, now)
        return True

    def _download_model(self, now: datetime) -> None:
        """Fetch the model in the background, and correct the forecast once it is here."""
        if self._download_after is not None and now < self._download_after:
            return
        self._download_after = now + DOWNLOAD_RETRY
        self.chronos_status = "downloading"

        async def download() -> None:
            try:
                await async_ensure_model(self.hass)
            except ModelDownloadError as err:
                _LOGGER.warning("Could not download Chronos-3, trying again in an hour: %s", err)
                self.chronos_status = f"download failed: {err}"
                return
            await self.async_request_refresh()

        if self.config_entry is not None:
            self.config_entry.async_create_background_task(self.hass, download(), f"{DOMAIN} model")

    def _correct(self, result: ForecastResult, clearness: np.ndarray) -> ForecastResult:
        """Scale every array, and the site total, by Chronos-3's correction or else the weather correction.

        The panels' own efficiency is already in the forecast, from the shading
        map; this is only how far the weather forecast's sky tends to miss.
        """
        scale = self.weather_bias.scale(clearness, dt_util.now().date().toordinal())
        scale = self._correction.scale(result.times, scale)
        self._scale_now = float(scale[result.now_index])
        ac = scaled_ac(self.system, result, scale)
        arrays = tuple(
            replace(entry, dc_power_w=entry.dc_power_w * scale, ac_power_w=ac[entry.name]) for entry in result.arrays
        )
        site_ac = np.sum([entry.ac_power_w for entry in arrays], axis=0) if arrays else result.ac_power_w
        return replace(result, arrays=arrays, ac_power_w=site_ac)

    def _band(self, result: ForecastResult) -> Band:
        """Work out P10 and P90: Chronos-3's own where it corrects the forecast, and the day's ratios elsewhere."""
        today = dt_util.now().date()
        midnights = tuple(
            np.datetime64(int(dt_util.start_of_local_day(today + timedelta(days=lead)).timestamp()), "s")
            for lead in range(BAND_LEADS + 1)
        )
        low = scale_by_day(result.times, midnights, tuple(bounds.low for bounds in self._bounds))
        high = scale_by_day(result.times, midnights, tuple(bounds.high for bounds in self._bounds))

        def power(*, total: bool) -> tuple[dict[str, FloatArray], dict[str, FloatArray]]:
            poor, good = self._correction.band(result.times, low, high, total=total)
            return scaled_ac(self.system, result, poor), scaled_ac(self.system, result, good)

        last_seconds = [midnight - np.timedelta64(1, "s") for midnight in midnights[1:]]
        return Band(
            hourly=power(total=False),
            total=power(total=True),
            calibrated=tuple(
                bounds.calibrated or self._correction.covers(last)
                for bounds, last in zip(self._bounds, last_seconds, strict=True)
            ),
        )

    def _learn(
        self, result: ForecastResult, clearness: np.ndarray, measured: dict[str, float | None], soc: float | None
    ) -> None:
        """Fold the present instant into the weather correction.

        Compared for the arrays with a power sensor, together, and only with
        every one of them read, the battery not full and nothing switched off.
        """
        sensed = [entry for entry in result.arrays if entry.name in self.power_sensors]
        if not sensed:
            return
        index = result.now_index
        readings = [measured.get(entry.name) for entry in sensed]
        capacity = {array.name: array.dc_capacity_w for array in self.system.arrays}
        usable = (
            all(value is not None for value in readings)
            and (soc is None or soc < CURTAILMENT_SOC_PCT)
            and not outage(
                [value or 0.0 for value in readings],
                [float(entry.dc_power_w[index]) for entry in sensed],
                [capacity.get(entry.name, 0.0) for entry in sensed],
            )
        )
        self.weather_bias.tick(
            _local_day(int(dt_util.utcnow().timestamp())),
            int(dt_util.utcnow().timestamp()),
            float(clearness[index]),
            float(sum(entry.dc_power_w[index] for entry in sensed)),
            float(sum(value for value in readings if value is not None)) if usable else None,
        )

    def _compute(
        self,
        weather: HourlyWeather,
        measured: dict[str, float | None] | None = None,
        soc: float | None = None,
    ) -> ForecastResult:
        """Run the model. Blocking; called in an executor."""
        start = np.datetime64(_present_step(dt_util.utcnow()), "s")
        # From local midnight, so the daily totals and the energy dashboard
        # describe the whole of today rather than only what is left of it.
        midnight = dt_util.start_of_local_day()
        grid = build_time_grid(start, history_start=np.datetime64(int(midnight.timestamp()), "s"))
        series = weather_from_hourly(
            hourly_times=weather.times,
            grid=grid,
            site=self.system.site,
            ghi=weather.ghi,
            temperature=weather.temperature,
            wind_speed_10m=weather.wind_speed_10m,
            direct_horizontal=weather.direct_horizontal,
            diffuse=weather.diffuse,
        )
        result = forecast(self.system, grid, series)
        result = replace(result, now_index=int(np.searchsorted(grid.times, start)))
        clearness = forecast_clearness(grid.times, self.system, series.ghi)

        if measured:
            self._learn(result, clearness, measured, soc)

        result = self._correct(result, clearness)
        self._track_band(result, measured or {}, soc)
        # Kept with the forecast it belongs to: the correction may be replaced while a sensor is read.
        return replace(result, band=self._band(result))

    def _track_band(self, result: ForecastResult, measured: dict[str, float | None], soc: float | None) -> None:
        """Compare the day's output with the forecasts made for it, and refresh the band.

        Measured against the arrays that have a power sensor, on both sides, so an
        array without one neither inflates the forecast nor goes missing from the
        actual. Without any, the band stays at its starting width.
        """
        today = dt_util.now()
        day = today.date().toordinal()
        midnight = dt_util.start_of_local_day(today)
        start = int(midnight.timestamp())
        end = int(dt_util.start_of_local_day(today.date() + timedelta(days=1)).timestamp())

        sensed = [entry for entry in result.arrays if entry.name in self.power_sensors]
        if sensed:
            snapshot = None
            if day not in self.band.snapshots:
                power = np.sum([entry.dc_power_w for entry in sensed], axis=0)
                # One hour spare, for the day the clocks go back.
                snapshot = hourly_snapshot(day, start, result.times, power, hours=BAND_LEADS * 24 + 1)
            self.band.start_day(day, start, end, snapshot)

            readings = [measured.get(entry.name) for entry in sensed]
            usable = all(value is not None for value in readings) and (soc is None or soc < CURTAILMENT_SOC_PCT)
            total = float(sum(value for value in readings if value is not None)) if usable else None
            self.band.tick(int(dt_util.utcnow().timestamp()), total)

        self._bounds = self.band.bounds(day)


def _present_step(now: datetime) -> int:
    """Return the epoch second of the forecast's present, which is on a five-minute step."""
    return int(now.timestamp()) // 300 * 300


def _local_day(epoch: int) -> int:
    """Return the local calendar day holding an instant, as a date ordinal."""
    return dt_util.as_local(dt_util.utc_from_timestamp(epoch)).date().toordinal()
