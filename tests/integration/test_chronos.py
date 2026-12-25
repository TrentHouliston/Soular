"""Chronos-3 inside Home Assistant: downloading it, forecasting with it, and doing without it."""

import asyncio
from collections.abc import Generator
from dataclasses import replace
from datetime import datetime, timedelta
import hashlib
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

from aiohttp import ClientError
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util
import numpy as np
import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry
from pytest_homeassistant_custom_component.test_util.aiohttp import AiohttpClientMocker, AiohttpClientMockResponse

from custom_components.soular import model
from custom_components.soular.const import (
    CONF_BATTERY_SOC_SENSOR,
    CONF_CHRONOS,
    CONF_INVERTER_AC_LIMIT,
    CONF_POWER_SENSOR,
)
from custom_components.soular.coordinator.coordinator import MAX_CORRECTION_AGE
from custom_components.soular.coordinator.hours import build_hours
from custom_components.soular.core.residual import CONTEXT_DAYS, MAX_HOURS
from custom_components.soular.model import (
    MODEL_URL,
    ModelDownloadError,
    async_ensure_model,
    async_remove_unused_model,
    model_path,
)
from tests.core.tiny_network import write_tiny_network
from tests.integration.conftest import ARRAY_DATA, build_entry, synthetic_weather

COORDINATOR = "custom_components.soular.coordinator.coordinator"
SOC = "sensor.battery"
EAST_NOW = "sensor.morisset_park_east_estimated_power_production_now"


@pytest.fixture
def contents(hass: HomeAssistant, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> bytes:
    """Provide the contents of a tiny model, which stands in for the one to download."""
    path = tmp_path / "tiny.safetensors"
    write_tiny_network(path)
    monkeypatch.setattr(model, "MODEL_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    hass.config.config_dir = str(tmp_path / "config")
    return path.read_bytes()


@pytest.fixture
def installed(hass: HomeAssistant, contents: bytes) -> Path:
    """Put the tiny model where a download would."""
    path = model_path(hass)
    path.parent.mkdir(parents=True)
    path.write_bytes(contents)
    return path


@pytest.fixture
def month() -> Generator[AsyncMock]:
    """Serve five weeks of weather, and a recorder that has seen steady output from every array."""
    weather = synthetic_weather(hours=24 * (CONTEXT_DAYS + 12), history_hours=24 * (CONTEXT_DAYS + 1))

    async def read(
        _hass: HomeAssistant, ids: set[str], start: datetime, end: datetime, *, period: str, value: str = "mean"
    ) -> dict[str, dict[int, float]]:
        assert period == "hour"
        first = int(start.timestamp()) // 3600 * 3600
        reading = 20.0 if value == "max" else 1500.0
        return {entity: dict.fromkeys(range(first, int(end.timestamp()) - 3599, 3600), reading) for entity in ids}

    with (
        patch(f"{COORDINATOR}.fetch", AsyncMock(return_value=weather)) as fetch,
        patch(f"{COORDINATOR}.async_read_history", side_effect=read),
        patch.object(fetch, "weather", weather, create=True),
    ):
        yield fetch


def site(*, chronos: bool = True, sensors: bool = True) -> MockConfigEntry:
    """Build a site that uses Chronos-3 on arrays with power sensors."""
    arrays = tuple({**a, CONF_POWER_SENSOR: f"sensor.{a['name']}"} if sensors else a for a in ARRAY_DATA)
    entry = build_entry(arrays)
    # Learned already, so setup does not also catch the weather correction up.
    return MockConfigEntry(
        domain=entry.domain,
        title=entry.title,
        data={**entry.data, CONF_CHRONOS: chronos, CONF_BATTERY_SOC_SENSOR: SOC},
        entry_id=entry.entry_id,
        unique_id=entry.unique_id,
        subentries_data=[
            {"data": dict(s.data), "subentry_type": s.subentry_type, "title": s.title, "unique_id": None}
            for s in entry.subentries.values()
        ],
    )


async def set_up(hass: HomeAssistant, entry: MockConfigEntry) -> Any:
    """Set the site up and return its coordinator."""
    await hass.config.async_set_time_zone("Australia/Sydney")
    entry.add_to_hass(hass)
    with patch(f"{COORDINATOR}.SoularCoordinator._async_backfill"):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done(wait_background_tasks=True)
    return entry.runtime_data.coordinator


async def test_it_is_downloaded_once(hass: HomeAssistant, contents: bytes, aioclient_mock: AiohttpClientMocker) -> None:
    """Sites that need it at the same time share a download, and later ones find it there."""
    aioclient_mock.get(MODEL_URL, content=contents)
    await asyncio.gather(async_ensure_model(hass), async_ensure_model(hass))
    await async_ensure_model(hass)
    assert aioclient_mock.call_count == 1
    assert [file.name for file in model_path(hass).parent.iterdir()] == [model_path(hass).name]
    assert model_path(hass).read_bytes() == contents


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        pytest.param({"exc": ClientError("no route")}, "no route", id="offline"),
        pytest.param({"exc": TimeoutError()}, "TimeoutError", id="timeout"),
        pytest.param({"status": 404}, "status 404", id="missing"),
        pytest.param({"content": b"<html>"}, "damaged", id="not-the-model"),
    ],
)
async def test_a_failed_download_leaves_nothing_behind(
    hass: HomeAssistant, contents: bytes, aioclient_mock: AiohttpClientMocker, answer: dict[str, Any], reason: str
) -> None:
    """It says why, and can be tried again."""
    aioclient_mock.get(MODEL_URL, **answer)
    with pytest.raises(ModelDownloadError, match=reason):
        await async_ensure_model(hass)
    assert list(model_path(hass).parent.iterdir()) == []


async def test_it_corrects_the_forecast(hass: HomeAssistant, installed: Path, month: AsyncMock) -> None:
    """The factors it gives are what every array is served with."""
    with patch(f"{COORDINATOR}.correct", return_value=np.full((3, MAX_HOURS), 0.5)) as corrected:
        coordinator = await set_up(hass, site())
    assert coordinator.chronos_status == "working"
    assert coordinator.weather_correction_now == pytest.approx(0.5)
    assert month.await_args is not None
    assert month.await_args.kwargs["past_days"] == CONTEXT_DAYS + 1

    hours, origin = corrected.call_args.args[1:3]
    assert origin == CONTEXT_DAYS * 24
    assert np.isfinite(hours.measured_w[:origin]).any()
    assert np.isnan(hours.measured_w[origin:]).all()

    halved = coordinator.data
    coordinator._correction.stop(0)
    await coordinator.async_refresh()
    # The hours before setup were never forecast with it, and it stops after a week.
    end = halved.times[halved.now_index] + np.timedelta64(MAX_HOURS - 1, "h")
    ahead = slice(halved.now_index, int(np.searchsorted(halved.times, end)))
    assert halved.ac_power_w[ahead].max() > 100.0
    np.testing.assert_allclose(coordinator.data.ac_power_w[ahead], 2 * halved.ac_power_w[ahead])


async def test_the_real_network_runs(hass: HomeAssistant, installed: Path, month: AsyncMock) -> None:
    """From the recorder to a sensor, with nothing replaced but the size of the network."""
    coordinator = await set_up(hass, site())
    assert coordinator.chronos_status == "working"
    assert np.isfinite(coordinator.data.ac_power_w).all()
    assert coordinator.data.ac_power_w.min() >= 0.0
    state = hass.states.get(EAST_NOW)
    assert state is not None
    float(state.state)


async def test_its_band_replaces_the_daily_one(hass: HomeAssistant, installed: Path, month: AsyncMock) -> None:
    """The power sensors carry each hour's P10 and P90, and the daily totals the narrower one of a whole day."""
    factors = np.repeat([[0.5], [0.2], [0.8]], MAX_HOURS, axis=1)
    with patch(f"{COORDINATOR}.correct", return_value=factors):
        await set_up(hass, site())

    def points(suffix: str) -> np.ndarray:
        state = hass.states.get(EAST_NOW + suffix)
        assert state is not None
        # Two days of the seven, which are all after the present.
        return np.array([point["value"] for point in state.attributes["forecast"]][:200])

    middle = points("")
    assert middle.max() > 100.0
    np.testing.assert_allclose(points("_p10"), middle * 0.4, atol=0.2)
    np.testing.assert_allclose(points("_p90"), middle * 1.6, atol=0.2)

    tomorrow = hass.states.get("sensor.morisset_park_east_estimated_energy_production_tomorrow")
    assert tomorrow is not None
    value = float(tomorrow.state)
    assert tomorrow.attributes["estimate10"] == pytest.approx(value * (1 - 0.9 * 0.6), abs=0.02)
    assert tomorrow.attributes["estimate90"] == pytest.approx(value * (1 + 0.7 * 0.6), abs=0.02)
    assert tomorrow.attributes["band_calibrated"] is True


async def test_it_runs_once_for_each_hour_and_weather(hass: HomeAssistant, installed: Path, month: AsyncMock) -> None:
    """Every five minutes would be work for the same answer."""
    with patch(f"{COORDINATOR}.correct", return_value=np.ones((3, MAX_HOURS))) as corrected:
        coordinator = await set_up(hass, site())
        await coordinator.async_refresh()
        assert corrected.call_count == 1
        coordinator._corrected_for = None
        await coordinator.async_refresh()
        assert corrected.call_count == 2


async def test_the_forecast_does_not_wait_for_the_download(
    hass: HomeAssistant, contents: bytes, month: AsyncMock, aioclient_mock: AiohttpClientMocker
) -> None:
    """Setup finishes without it, and the correction starts once it arrives."""
    aioclient_mock.get(MODEL_URL, content=contents)
    coordinator = await set_up(hass, site())
    assert coordinator.data.ac_power_w.max() > 0.0
    assert model_path(hass).exists()
    await coordinator.async_refresh()
    assert coordinator.chronos_status == "working"


@pytest.mark.parametrize("trouble", ["download", "network", "history"])
async def test_trouble_only_costs_the_correction(
    hass: HomeAssistant, contents: bytes, month: AsyncMock, aioclient_mock: AiohttpClientMocker, trouble: str
) -> None:
    """Offline, a broken file or a new install all leave the ordinary forecast in place."""
    aioclient_mock.get(MODEL_URL, exc=ClientError("no route"))
    if trouble != "download":
        path = model_path(hass)
        path.parent.mkdir(parents=True)
        path.write_bytes(b"broken" if trouble == "network" else contents)
    if trouble == "history":
        with patch(f"{COORDINATOR}.async_read_history", AsyncMock(return_value={})):
            coordinator = await set_up(hass, site())
    else:
        coordinator = await set_up(hass, site())
    expected = {"download": "download failed: no route", "network": "failed", "history": "too little history"}[trouble]
    assert coordinator.chronos_status.startswith(expected)
    assert coordinator.last_update_success
    assert coordinator.data.ac_power_w.max() > 0.0


@pytest.mark.parametrize(
    ("entry", "status"),
    [
        pytest.param(site(chronos=False), "off", id="off"),
        pytest.param(site(sensors=False), "no power sensors", id="nothing-measured"),
    ],
)
async def test_it_is_left_alone_when_not_wanted_or_not_useful(
    hass: HomeAssistant, contents: bytes, month: AsyncMock, aioclient_mock: AiohttpClientMocker, entry: Any, status: str
) -> None:
    """Nothing is downloaded."""
    coordinator = await set_up(hass, entry)
    assert coordinator.chronos_status == status
    assert aioclient_mock.call_count == 0


async def test_the_model_goes_with_the_last_site(hass: HomeAssistant, installed: Path, month: AsyncMock) -> None:
    """Ninety megabytes are not left behind."""
    entry = site()
    await set_up(hass, entry)
    kept = list(installed.parent.iterdir())
    await hass.config_entries.async_remove(entry.entry_id)
    await hass.async_block_till_done()
    assert kept == [installed]
    assert list(installed.parent.iterdir()) == []


async def test_a_download_stops_when_nothing_wants_it(
    hass: HomeAssistant, contents: bytes, aioclient_mock: AiohttpClientMocker
) -> None:
    """Otherwise it would leave the model behind after the last site had gone."""
    asked, answer = asyncio.Event(), asyncio.Event()

    async def slowly(method: str, url: Any, _data: Any) -> AiohttpClientMockResponse:
        asked.set()
        await answer.wait()
        return AiohttpClientMockResponse(method, url, response=contents)

    aioclient_mock.get(MODEL_URL, side_effect=slowly)
    waiting = asyncio.create_task(async_ensure_model(hass))
    await asked.wait()
    await async_remove_unused_model(hass)
    answer.set()
    await asyncio.wait([waiting])
    await hass.async_block_till_done(wait_background_tasks=True)
    assert list(model_path(hass).parent.iterdir()) == []


async def test_an_old_correction_is_dropped_within_the_hour(
    hass: HomeAssistant, installed: Path, month: AsyncMock
) -> None:
    """Even when this hour's run has been and found too little to go on."""
    with patch(f"{COORDINATOR}.correct", return_value=np.full((3, MAX_HOURS), 0.5)):
        coordinator = await set_up(hass, site())
    assert coordinator.weather_correction_now == pytest.approx(0.5)
    coordinator.chronos_at -= MAX_CORRECTION_AGE + timedelta(minutes=1)
    done = coordinator._corrected_for
    await coordinator.async_refresh()
    assert coordinator._corrected_for == done
    assert coordinator.weather_correction_now != pytest.approx(0.5)


async def test_hours_that_say_nothing_about_the_sky_are_unknown(
    hass: HomeAssistant, installed: Path, month: AsyncMock
) -> None:
    """A full battery, a dead array or anything missing leaves the hour out."""
    coordinator = await set_up(hass, site())
    system, sensors = coordinator.system, coordinator.power_sensors
    now = int(dt_util.utcnow().timestamp())
    weather = month.weather  # type: ignore[attr-defined]
    steady = {
        entity: dict.fromkeys(range(now // 3600 * 3600 - 28 * 86400, now, 3600), 1500.0) for entity in sensors.values()
    }

    whole, origin = build_hours(system, weather, sensors, steady, None, now)
    noon = int(np.argmax(whole.physics_w[:origin]))
    start = int(whole.starts[noon])
    assert whole.measured_w[noon] == pytest.approx(1500.0 * len(sensors))

    east = sensors["east"]
    charge = dict.fromkeys(whole.starts.tolist(), 50.0)
    full, _ = build_hours(system, weather, sensors, steady, charge | {start: 98.0}, now)
    unread = {hour: value for hour, value in charge.items() if hour != start}
    uncharged, _ = build_hours(system, weather, sensors, steady, unread, now)
    ghi = np.where(weather.times.astype("datetime64[s]").astype(np.int64) == start + 3600, np.nan, weather.ghi)
    unseen, _ = build_hours(system, replace(weather, ghi=ghi), sensors, steady, None, now)
    dead, _ = build_hours(system, weather, sensors, steady | {east: steady[east] | {start: 0.0}}, None, now)
    missing = {hour: value for hour, value in steady[east].items() if hour != start}
    gap, _ = build_hours(system, weather, sensors, steady | {east: missing}, None, now)
    for hours in (full, uncharged, unseen, dead, gap):
        assert np.isnan(hours.measured_w[noon])
        assert np.isfinite(hours.measured_w[noon - 1])


async def test_the_inverter_limit_holds(hass: HomeAssistant, installed: Path, month: AsyncMock) -> None:
    """Neither the forecast nor its P90 promises more than the inverter can deliver."""
    entry = site()
    limit = 6000.0
    limited = MockConfigEntry(
        domain=entry.domain,
        title=entry.title,
        data={**entry.data, CONF_INVERTER_AC_LIMIT: limit},
        subentries_data=[
            {"data": dict(s.data), "subentry_type": s.subentry_type, "title": s.title, "unique_id": None}
            for s in entry.subentries.values()
        ],
    )
    factors = np.repeat([[1.2], [1.0], [2.0]], MAX_HOURS, axis=1)
    with patch(f"{COORDINATOR}.correct", return_value=factors):
        result = (await set_up(hass, limited)).data
    assert result.ac_power_w.max() == pytest.approx(limit)
    assert result.band is not None
    low, high = (np.sum(list(power.values()), axis=0) for power in result.band.hourly)
    assert high.max() == pytest.approx(limit)
    assert (low <= result.ac_power_w + 1e-6).all()
    # With twice the DC the inverter can take, a sixth less still fills it.
    noon = int(np.argmax(np.sum([entry.dc_power_w for entry in result.arrays], axis=0)))
    assert low[noon] == pytest.approx(limit)


async def test_a_file_that_cannot_be_removed_is_left(hass: HomeAssistant, installed: Path, month: AsyncMock) -> None:
    """A site that does not use the model still sets up, and says so."""
    with (
        patch.object(Path, "unlink", side_effect=PermissionError("read-only")),
        patch("custom_components.soular.model._LOGGER.warning") as warned,
    ):
        coordinator = await set_up(hass, site(chronos=False))
    assert coordinator.last_update_success
    warned.assert_called_once()


async def test_the_download_is_on_the_disk_before_it_is_used(
    hass: HomeAssistant, contents: bytes, aioclient_mock: AiohttpClientMocker
) -> None:
    """A power cut must not leave a broken file under the final name."""
    aioclient_mock.get(MODEL_URL, content=contents)
    with (
        patch("custom_components.soular.model.os.fsync", side_effect=OSError("disk error")) as flushed,
        pytest.raises(ModelDownloadError, match="disk error"),
    ):
        await async_ensure_model(hass)
    assert flushed.called
    assert not model_path(hass).exists()
