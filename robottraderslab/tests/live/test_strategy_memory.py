import json
import logging
from pathlib import Path
from typing import Any

import pytest
from live_cycle_helpers import messages_at

from robottraderslab.live.strategy_memory import (
    memory_file,
    read_memory,
    write_memory,
)

LOCK = {"reentry": {"BTC/USDT:USDT": {"long": {"stopped_at": "2026-11-29T10:15:00"}}}}


def test_the_memory_sits_in_the_tool_folder_beside_the_configuration(tmp_path):
    placed = memory_file(tmp_path / "pilot" / "bot.toml")

    assert placed == tmp_path / "pilot" / ".rtlab" / "bot.memory.json"


def test_a_written_memory_is_read_back(tmp_path):
    memory_path = tmp_path / ".rtlab" / "bot.memory.json"

    write_memory(memory_path, LOCK)

    assert read_memory(memory_path) == LOCK


def test_the_file_names_its_version_beside_the_memory(tmp_path):
    memory_path = tmp_path / "bot.memory.json"

    write_memory(memory_path, LOCK)

    assert json.loads(memory_path.read_text()) == {"version": 1, "memory": LOCK}


def test_a_write_leaves_no_file_beside_the_memory(tmp_path):
    memory_path = tmp_path / "bot.memory.json"

    write_memory(memory_path, LOCK)

    assert [file.name for file in tmp_path.iterdir()] == ["bot.memory.json"]


def test_a_second_write_replaces_the_first(tmp_path):
    memory_path = tmp_path / "bot.memory.json"
    write_memory(memory_path, LOCK)

    write_memory(memory_path, {})

    assert read_memory(memory_path) == {}


def test_a_missing_file_is_the_first_cycle_and_logs_only_at_debug(tmp_path, caplog):
    with caplog.at_level(logging.DEBUG):
        strategy_memory = read_memory(tmp_path / "bot.memory.json")

    assert strategy_memory == {}
    assert len(messages_at(caplog, logging.DEBUG)) == 1
    assert len(caplog.records) == 1


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        "[1, 2]",
        '{"version": 1}',
        '{"version": 1, "memory": [1]}',
        '{"version": 2, "memory": {"reentry": {}}}',
        '{"memory": {"reentry": {}}}',
    ],
)
def test_a_file_that_is_no_memory_of_this_version_reads_as_empty_with_a_warning(
    tmp_path, caplog, content
):
    memory_path = tmp_path / "bot.memory.json"
    memory_path.write_text(content)

    with caplog.at_level(logging.DEBUG):
        strategy_memory = read_memory(memory_path)

    assert strategy_memory == {}
    warnings = messages_at(caplog, logging.WARNING)
    assert len(warnings) == 1
    assert str(memory_path) in warnings[0]


def test_a_file_that_cannot_be_read_reads_as_empty_with_a_warning(tmp_path, caplog):
    memory_path = tmp_path / "bot.memory.json"
    memory_path.mkdir()

    with caplog.at_level(logging.DEBUG):
        strategy_memory = read_memory(memory_path)

    assert strategy_memory == {}
    assert str(memory_path) in messages_at(caplog, logging.WARNING)[0]


def test_a_file_that_is_not_text_reads_as_empty_with_a_warning(tmp_path, caplog):
    memory_path = tmp_path / "bot.memory.json"
    memory_path.write_bytes(b"\xff\xfe\x00")

    with caplog.at_level(logging.DEBUG):
        strategy_memory = read_memory(memory_path)

    assert strategy_memory == {}
    assert str(memory_path) in messages_at(caplog, logging.WARNING)[0]


def test_a_folder_that_cannot_be_created_logs_an_error_and_writes_nothing(
    tmp_path, caplog
):
    blocker = tmp_path / ".rtlab"
    blocker.write_text("a file where the folder belongs")
    memory_path = blocker / "bot.memory.json"

    write_memory(memory_path, LOCK)

    assert blocker.read_text() == "a file where the folder belongs"
    assert str(memory_path) in messages_at(caplog, logging.ERROR)[0]


def test_a_refused_replace_keeps_the_previous_file_and_logs_an_error(
    tmp_path, caplog, monkeypatch
):
    memory_path = tmp_path / "bot.memory.json"
    write_memory(memory_path, LOCK)

    def refuse(self: Path, target: Path) -> Path:
        raise PermissionError("held open by another process")

    monkeypatch.setattr(Path, "replace", refuse)

    write_memory(memory_path, {"other": 1})

    assert read_memory(memory_path) == LOCK
    assert str(memory_path) in messages_at(caplog, logging.ERROR)[0]


def _circular() -> dict[str, Any]:
    strategy_memory: dict[str, Any] = {}
    strategy_memory["self"] = strategy_memory
    return strategy_memory


@pytest.mark.parametrize(
    "strategy_memory", [{"moment": object()}, _circular()], ids=["not-json", "circular"]
)
def test_a_memory_json_cannot_hold_logs_an_error_and_keeps_the_previous_file(
    tmp_path, caplog, strategy_memory
):
    memory_path = tmp_path / "bot.memory.json"
    write_memory(memory_path, LOCK)

    write_memory(memory_path, strategy_memory)

    assert read_memory(memory_path) == LOCK
    assert str(memory_path) in messages_at(caplog, logging.ERROR)[0]
