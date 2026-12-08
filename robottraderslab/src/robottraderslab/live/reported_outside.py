import json
import logging
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from robottraderslab._internal import replace_json, tool_file
from robottraderslab_core.engine import ReportedOutside

logger = logging.getLogger(__name__)

_REPORTED_SUFFIX = ".reported.json"
_VERSION = 1
_VERSION_KEY = "version"
_ACCOUNTS_KEY = "accounts"
_STEPS_KEY = "steps"
_FILLS_KEY = "fills"
_UNATTRIBUTED_KEY = "unattributed"

type Reports = Mapping[str, Mapping[str, ReportedOutside]]

_KEPT_IN_PROCESS: dict[str, dict[str, dict[str, ReportedOutside]]] = {}


def reported_file(config_file: Path) -> Path:
    """Return where the bot keeps what it last reported of the quantities held outside its strategy.

    The file sits in the `.rtlab` folder beside the configuration file.
    """
    return tool_file(config_file, _REPORTED_SUFFIX)


def reports_kept_in_process(bot_name: str) -> dict[str, dict[str, ReportedOutside]]:
    """Return what a bot with no folder reported in this process, the same for each of its cycles.

    Args:
        bot_name: The bot's `name`, which names it among the bots of the process.
    """
    return _KEPT_IN_PROCESS.setdefault(bot_name, {})


def keep_in_process(
    kept: dict[str, dict[str, ReportedOutside]], reported: Reports
) -> None:
    """Replace what `kept` holds with what the cycle reported.

    Args:
        kept: What `reports_kept_in_process` returned for the bot.
        reported: What the cycle reported, by account name, then by the
            symbol's name.
    """
    kept.clear()
    kept.update(
        (account_name, dict(of_account))
        for account_name, of_account in reported.items()
    )


def keep_reported(path: Path, stored: Reports | None, reported: Reports) -> None:
    """Replace the file with what the cycle reported, when it differs from what was read.

    Every symbol reported is kept, at nothing outside the strategy too, so the
    next cycle tells a symbol it reported from one it never did, and what was
    read of a symbol the strategy does not declare on that account is dropped
    at DEBUG. A reader meets the previous file or the new one whole,
    never part of one. A write that fails logs an ERROR naming the file and
    leaves the previous file in place, so the next cycle reports again what this
    one reported.

    Args:
        stored: What `read_reported` read at the start of the cycle; None for
            a file it could not use, which is replaced whatever the cycle
            reported.
        reported: What the cycle reported, by account name, then by the
            symbol's name.
    """
    content = _content_of(reported)
    if stored is not None:
        _log_dropped(stored, reported)
        if content == _content_of(stored):
            return
    try:
        replace_json(path, {_VERSION_KEY: _VERSION, _ACCOUNTS_KEY: content})
    except OSError as e:
        logger.error(
            "Cannot keep what was reported of the quantities held outside the "
            "strategy `%s`, so the next cycle reports them again: %s",
            path,
            e,
        )


def read_reported(path: Path) -> dict[str, dict[str, ReportedOutside]] | None:
    """Read what the bot last reported.

    A missing file reads as nothing reported and logs at DEBUG. A file that
    cannot be read, cannot be parsed or is not a report of this version logs a
    WARNING naming the file, and the cycle reports every quantity held outside
    the strategy again.

    Returns:
        What was reported, by account name, then by the symbol's name; None
        when the file cannot be used.
    """
    try:
        return _reports_of(json.loads(path.read_text()))
    except FileNotFoundError:
        logger.debug(
            "Nothing reported yet of the quantities held outside the strategy at `%s`",
            path,
        )
        return {}
    except (OSError, ValueError) as e:
        logger.warning(
            "Reporting every quantity held outside the strategy again, `%s`: %s",
            path,
            e,
        )
        return None


def _log_dropped(stored: Reports, reported: Reports) -> None:
    for account_name, of_account in stored.items():
        declared = reported.get(account_name, {})
        for symbol in of_account.keys() - declared.keys():
            logger.debug(
                "%s on account %s: what was reported of it is dropped, since the "
                "strategy no longer declares it",
                symbol,
                account_name,
            )


def _content_of(reports: Reports) -> dict[str, dict[str, dict[str, Any]]]:
    content = {
        account_name: _entries_of(of_account)
        for account_name, of_account in sorted(reports.items())
    }
    return {
        account_name: entries for account_name, entries in content.items() if entries
    }


def _entries_of(of_account: Mapping[str, ReportedOutside]) -> dict[str, dict[str, Any]]:
    return {
        str(symbol): _entry_of(entry) for symbol, entry in sorted(of_account.items())
    }


def _entry_of(entry: ReportedOutside) -> dict[str, Any]:
    written: dict[str, Any] = {
        _STEPS_KEY: entry.steps,
        _FILLS_KEY: {
            execution_id: moment.isoformat()
            for execution_id, moment in sorted(entry.fills.items())
        },
    }
    if entry.unattributed:
        written[_UNATTRIBUTED_KEY] = True
    return written


def _reports_of(stored: Any) -> dict[str, dict[str, ReportedOutside]]:
    """Return the reports a version 1 file holds.

    Raises:
        ValueError: If the file holds no version 1 report, naming what is wrong.
    """
    if not isinstance(stored, dict) or stored.get(_VERSION_KEY) != _VERSION:
        raise ValueError(f"not a version {_VERSION} report")
    accounts = _object_of(stored.get(_ACCOUNTS_KEY), _ACCOUNTS_KEY)
    return {
        account_name: _entries_read(_object_of(of_account, account_name))
        for account_name, of_account in accounts.items()
    }


def _object_of(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"`{name}` is not an object")
    return value


def _entries_read(of_account: dict[str, Any]) -> dict[str, ReportedOutside]:
    return {
        symbol: _reported_of(_object_of(entry, symbol))
        for symbol, entry in of_account.items()
    }


def _reported_of(entry: dict[str, Any]) -> ReportedOutside:
    steps = entry.get(_STEPS_KEY)
    if type(steps) is not int:
        raise ValueError(f"`{_STEPS_KEY}` is not a whole number")
    fills = _object_of(entry.get(_FILLS_KEY), _FILLS_KEY)
    unattributed = entry.get(_UNATTRIBUTED_KEY, False)
    if not isinstance(unattributed, bool):
        raise ValueError(f"`{_UNATTRIBUTED_KEY}` is not true or false")
    return ReportedOutside(
        steps,
        {execution_id: _moment_of(moment) for execution_id, moment in fills.items()},
        unattributed,
    )


def _moment_of(written: Any) -> datetime:
    if not isinstance(written, str):
        raise ValueError(f"the moment `{written}` is not text")
    moment = datetime.fromisoformat(written)
    if moment.tzinfo is None:
        raise ValueError(f"the moment `{written}` names no time zone")
    return moment
