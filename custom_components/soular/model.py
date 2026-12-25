"""Fetch the file that Chronos-3 forecasts with, and remove it when nothing needs it."""

import asyncio
import hashlib
from http import HTTPStatus
import logging
import os
from pathlib import Path

import aiohttp
from homeassistant.core import HomeAssistant
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.util.hass_dict import HassKey

from custom_components.soular.const import CONF_CHRONOS, DOMAIN

_LOGGER = logging.getLogger(__name__)

MODEL_URL = (
    "https://huggingface.co/amazon/chronos-3-mini/resolve/beab35ff4ac40b6a0c1c814cc2911c87af64cc2f/model.safetensors"
)
MODEL_SHA256 = "dc42c2b3f18cfac3838af76fc325a54a88ddf44b170268a80f719b133504ca4c"

# The whole download can take long, but no single part of it should.
_TIMEOUT = aiohttp.ClientTimeout(total=None, connect=30, sock_read=60)
_PART_BYTES = 1024 * 1024
_DOWNLOAD: HassKey[asyncio.Task[None]] = HassKey(f"{DOMAIN}_model_download")


class ModelDownloadError(Exception):
    """The model could not be fetched."""


def model_path(hass: HomeAssistant) -> Path:
    """Return where the model is kept, which recent versions of Home Assistant leave out of backups."""
    return Path(hass.config.path(".cache", DOMAIN, f"chronos-3-mini-{MODEL_SHA256[:8]}.safetensors"))


async def async_ensure_model(hass: HomeAssistant) -> None:
    """Download the model unless it is there already. Sites that need it at once share a download."""
    path = model_path(hass)
    if await hass.async_add_executor_job(path.exists):
        return
    task = hass.data.get(_DOWNLOAD)
    if task is None or task.done():
        task = hass.async_create_background_task(_async_download(hass, path), f"{DOMAIN}_model_download")
        hass.data[_DOWNLOAD] = task
    try:
        await asyncio.shield(task)
    except (aiohttp.ClientError, TimeoutError, OSError, ValueError) as err:
        raise ModelDownloadError(str(err) or type(err).__name__) from err


async def async_remove_unused_model(hass: HomeAssistant, *, leaving: str | None = None) -> None:
    """Delete the model, or stop fetching it, unless a site other than the one ``leaving`` still wants it."""
    if any(
        entry.data.get(CONF_CHRONOS) and entry.entry_id != leaving
        for entry in hass.config_entries.async_entries(DOMAIN)
    ):
        return
    task = hass.data.get(_DOWNLOAD)
    if task is not None and not task.done():
        # Left alone it would put the file back after this.
        task.cancel()
        await asyncio.wait([task])
    try:
        await hass.async_add_executor_job(lambda: model_path(hass).unlink(missing_ok=True))
    except OSError as err:
        # A file left behind is no reason for a site that does not need it to fail.
        _LOGGER.warning("Could not remove Chronos-3: %s", err)


async def _async_download(hass: HomeAssistant, path: Path) -> None:
    _LOGGER.info("Downloading Chronos-3 from %s", MODEL_URL)
    partial = path.with_suffix(".partial")
    digest = hashlib.sha256()

    def begin() -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial.write_bytes(b"")

    def append(part: bytes) -> None:
        with partial.open("ab") as file:
            file.write(part)
        digest.update(part)

    def finish() -> None:
        # On the disk before it gets its name: a power cut could otherwise leave
        # a broken file that looks complete, and so is never fetched again.
        with partial.open("rb+") as file:
            os.fsync(file.fileno())
        partial.replace(path)

    await hass.async_add_executor_job(begin)
    try:
        async with async_get_clientsession(hass).get(MODEL_URL, timeout=_TIMEOUT) as response:
            if response.status != HTTPStatus.OK:
                msg = f"the server answered with status {response.status}"
                raise ValueError(msg)
            async for part in response.content.iter_chunked(_PART_BYTES):
                await hass.async_add_executor_job(append, part)
        if digest.hexdigest() != MODEL_SHA256:
            msg = "the file is damaged"
            raise ValueError(msg)
        await hass.async_add_executor_job(finish)
    finally:
        await hass.async_add_executor_job(lambda: partial.unlink(missing_ok=True))
