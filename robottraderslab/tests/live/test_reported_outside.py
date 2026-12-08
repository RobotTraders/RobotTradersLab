import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import pytest
from live_cycle_helpers import messages_at

from robottraderslab.live.reported_outside import (
    keep_reported,
    read_reported,
    reported_file,
    reports_kept_in_process,
)
from robottraderslab_core.engine import ReportedOutside

OPENED_AT = datetime(2024, 1, 1, 5, tzinfo=UTC)
CLOSED_AT = datetime(2024, 1, 2, 5, tzinfo=UTC)
STANDING = {
    "pilot": {
        "BTC/USDT:USDT": ReportedOutside(
            steps=100000000, fills={"by-hand-1": OPENED_AT}
        )
    }
}
STANDING_JSON = {
    "version": 1,
    "accounts": {
        "pilot": {
            "BTC/USDT:USDT": {
                "steps": 100000000,
                "fills": {"by-hand-1": "2024-01-01T05:00:00+00:00"},
            }
        }
    },
}


def test_the_report_file_sits_in_the_tool_folder_beside_the_configuration(tmp_path):
    placed = reported_file(tmp_path / "pilot" / "bot.toml")

    assert placed == tmp_path / "pilot" / ".rtlab" / "bot.reported.json"


def test_a_kept_report_is_read_back(tmp_path):
    report_path = tmp_path / ".rtlab" / "bot.reported.json"

    keep_reported(report_path, {}, STANDING)

    assert read_reported(report_path) == STANDING


def test_the_file_names_its_version_beside_each_account_and_symbol(tmp_path):
    report_path = tmp_path / "bot.reported.json"

    keep_reported(report_path, {}, STANDING)

    assert json.loads(report_path.read_text()) == STANDING_JSON


def test_a_symbol_left_unattributed_is_kept_with_its_mark(tmp_path):
    report_path = tmp_path / "bot.reported.json"
    unattributed = {
        "pilot": {"BTC/USDT:USDT": ReportedOutside(steps=0, unattributed=True)}
    }

    keep_reported(report_path, {}, unattributed)

    assert read_reported(report_path) == unattributed


def test_a_symbol_holding_nothing_is_kept_at_nothing(tmp_path):
    report_path = tmp_path / "bot.reported.json"
    reported = {
        "pilot": {
            **STANDING["pilot"],
            "ETH/USDT:USDT": ReportedOutside(),
        },
        "spare": {"SOL/USDT:USDT": ReportedOutside()},
    }

    keep_reported(report_path, {}, reported)

    assert json.loads(report_path.read_text()) == {
        "version": 1,
        "accounts": {
            "pilot": {
                **STANDING_JSON["accounts"]["pilot"],
                "ETH/USDT:USDT": {"steps": 0, "fills": {}},
            },
            "spare": {"SOL/USDT:USDT": {"steps": 0, "fills": {}}},
        },
    }


def test_a_report_equal_to_the_stored_one_writes_nothing(tmp_path):
    report_path = tmp_path / "bot.reported.json"

    keep_reported(report_path, STANDING, STANDING)

    assert not report_path.exists()


def test_a_file_that_could_not_be_used_is_replaced(tmp_path):
    report_path = tmp_path / "bot.reported.json"
    report_path.write_text("{not json")

    keep_reported(report_path, None, {"pilot": {"BTC/USDT:USDT": ReportedOutside()}})

    assert json.loads(report_path.read_text()) == {
        "version": 1,
        "accounts": {"pilot": {"BTC/USDT:USDT": {"steps": 0, "fills": {}}}},
    }


def test_a_write_leaves_no_file_beside_the_report(tmp_path):
    report_path = tmp_path / "bot.reported.json"

    keep_reported(report_path, {}, STANDING)

    assert [file.name for file in tmp_path.iterdir()] == ["bot.reported.json"]


def test_a_changed_report_replaces_the_stored_one(tmp_path):
    report_path = tmp_path / "bot.reported.json"
    keep_reported(report_path, {}, STANDING)
    gone = {
        "pilot": {
            "BTC/USDT:USDT": ReportedOutside(
                steps=0, fills={"by-hand-1": OPENED_AT, "by-hand-2": CLOSED_AT}
            )
        }
    }

    keep_reported(report_path, STANDING, gone)

    assert read_reported(report_path) == gone


def test_an_account_no_longer_declared_is_dropped_at_debug(tmp_path, caplog):
    report_path = tmp_path / "bot.reported.json"
    stored = {**STANDING, "gone": STANDING["pilot"]}

    with caplog.at_level(logging.DEBUG):
        keep_reported(report_path, stored, STANDING)

    assert read_reported(report_path) == STANDING
    assert messages_at(caplog, logging.DEBUG) == [
        "BTC/USDT:USDT on account gone: what was reported of it is dropped, "
        "since the strategy no longer declares it"
    ]


def test_a_missing_file_reads_as_nothing_reported_at_debug(tmp_path, caplog):
    with caplog.at_level(logging.DEBUG):
        reported = read_reported(tmp_path / "bot.reported.json")

    assert reported == {}
    assert len(messages_at(caplog, logging.DEBUG)) == 1
    assert len(caplog.records) == 1


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        "[1, 2]",
        '{"version": 1}',
        '{"version": 1, "accounts": [1]}',
        '{"version": 0, "accounts": {}}',
        '{"version": 2, "accounts": {}}',
        '{"accounts": {}}',
        '{"version": 1, "accounts": {"pilot": [1]}}',
        '{"version": 1, "accounts": {"pilot": {"BTC/USDT:USDT": {"fills": {}}}}}',
        '{"version": 1, "accounts": {"pilot": {"BTC/USDT:USDT": '
        '{"steps": "1", "fills": {}}}}}',
        '{"version": 1, "accounts": {"pilot": {"BTC/USDT:USDT": '
        '{"steps": true, "fills": {}}}}}',
        '{"version": 1, "accounts": {"pilot": {"BTC/USDT:USDT": '
        '{"steps": 1, "fills": [1]}}}}',
        '{"version": 1, "accounts": {"pilot": {"BTC/USDT:USDT": '
        '{"steps": 1, "fills": {"e1": "yesterday"}}}}}',
        '{"version": 1, "accounts": {"pilot": {"BTC/USDT:USDT": '
        '{"steps": 1, "fills": {"e1": "2024-01-01T05:00:00"}}}}}',
        '{"version": 1, "accounts": {"pilot": {"BTC/USDT:USDT": '
        '{"steps": 1, "fills": {}, "unattributed": "yes"}}}}',
        '{"version": 1, "accounts": {"pilot": {"BTC/USDT:USDT": {"steps": 1}}}}',
        '{"version": 1, "accounts": {"pilot": {"BTC/USDT:USDT": '
        '{"steps": 1, "fills": {"e1": 5}}}}}',
    ],
)
def test_a_file_that_is_no_report_of_this_version_reads_as_unusable_with_a_warning(
    tmp_path, caplog, content
):
    report_path = tmp_path / "bot.reported.json"
    report_path.write_text(content)

    with caplog.at_level(logging.DEBUG):
        reported = read_reported(report_path)

    assert reported is None
    warnings = messages_at(caplog, logging.WARNING)
    assert len(warnings) == 1
    assert str(report_path) in warnings[0]


def test_a_file_that_cannot_be_read_reads_as_unusable_with_a_warning(tmp_path, caplog):
    report_path = tmp_path / "bot.reported.json"
    report_path.mkdir()

    with caplog.at_level(logging.DEBUG):
        reported = read_reported(report_path)

    assert reported is None
    assert str(report_path) in messages_at(caplog, logging.WARNING)[0]


def test_a_folder_that_cannot_be_created_logs_an_error_and_writes_nothing(
    tmp_path, caplog
):
    blocker = tmp_path / ".rtlab"
    blocker.write_text("a file where the folder belongs")
    report_path = blocker / "bot.reported.json"

    keep_reported(report_path, {}, STANDING)

    assert blocker.read_text() == "a file where the folder belongs"
    assert messages_at(caplog, logging.ERROR)[0].startswith(
        "Cannot keep what was reported of the quantities held outside the "
        f"strategy `{report_path}`, so the next cycle reports them again: "
    )


def test_a_refused_replace_keeps_the_previous_file_and_logs_an_error(
    tmp_path, caplog, monkeypatch
):
    report_path = tmp_path / "bot.reported.json"
    keep_reported(report_path, {}, STANDING)

    def refuse(self: Path, target: Path) -> Path:
        raise PermissionError("held open by another process")

    monkeypatch.setattr(Path, "replace", refuse)

    keep_reported(report_path, STANDING, {})

    assert read_reported(report_path) == STANDING
    assert str(report_path) in messages_at(caplog, logging.ERROR)[0]


def test_a_bot_with_no_folder_keeps_its_reports_by_its_name_for_the_process():
    kept = reports_kept_in_process("notebook-bot")

    assert reports_kept_in_process("notebook-bot") is kept
    assert reports_kept_in_process("another-notebook-bot") is not kept
