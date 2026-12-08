import asyncio
import logging
import sys
from collections.abc import Callable
from itertools import chain
from pathlib import Path
from typing import Any
from unittest.mock import create_autospec

import pytest
from fake_discord import FakeDiscord

from robottraderslab.scheduler import main

PLUGIN_PACKAGE = "robottraderslab_discord_notifications"
CHOSEN_GREEN = 0x123456
LAUNCH_LINE = "Launching pilot"


def test_a_registry_colour_paints_the_schedulers_own_log_messages(make_registry, venue):
    registry_file = make_registry(f"green = {CHOSEN_GREEN:#x}\n")

    main(registry_file)
    _flush_the_log_handlers()

    assert _embed_describing(venue, LAUNCH_LINE)["color"] == CHOSEN_GREEN


@pytest.fixture
def make_registry(
    tmp_path: Path, venue: FakeDiscord, monkeypatch: pytest.MonkeyPatch
) -> Callable[[str], Path]:
    monkeypatch.setenv("DISCORD_GREEN", "0x2ecc71")

    def make(notifier_settings: str) -> Path:
        bot_config = tmp_path / "pilot" / "bot.toml"
        bot_config.parent.mkdir()
        bot_config.write_text("[strategy]\nstrategy_class = 'dummy'\n")
        (tmp_path / "secrets.toml").write_text(
            f'[[secrets]]\nname = "scheduler_discord"\nwebhook_url = "{venue.url()}"\n'
        )
        registry_file = tmp_path / "scheduler.toml"
        registry_file.write_text(
            'secrets_file = "secrets.toml"\n'
            '[[bot]]\nconfig = "pilot"\n'
            f"[notifier.discord]\n{notifier_settings}"
            "[notifier.discord.log]\n"
            'secret_name = "scheduler_discord"\n'
            'level = "INFO"\n'
        )
        return registry_file

    return make


@pytest.fixture(autouse=True)
def _import_the_plugin_afresh(monkeypatch: pytest.MonkeyPatch) -> None:
    """Drop the loaded plugin, whose palette is read once at its first import."""
    for module_name in list(sys.modules):
        if module_name == PLUGIN_PACKAGE or module_name.startswith(
            PLUGIN_PACKAGE + "."
        ):
            monkeypatch.delitem(sys.modules, module_name)


@pytest.fixture(autouse=True)
def _launched_bots_exit_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    process = create_autospec(asyncio.subprocess.Process, instance=True)
    process.wait.return_value = 0
    process.communicate.return_value = (None, b"")
    monkeypatch.setattr(
        asyncio,
        "create_subprocess_exec",
        create_autospec(asyncio.create_subprocess_exec, return_value=process),
    )


def _flush_the_log_handlers() -> None:
    for log_handler in logging.getLogger().handlers:
        log_handler.flush()


def _embed_describing(discord_venue: FakeDiscord, description: str) -> dict[str, Any]:
    posted_embeds = chain.from_iterable(
        arrival.body["embeds"] for arrival in discord_venue.arrivals
    )
    return next(embed for embed in posted_embeds if embed["description"] == description)
