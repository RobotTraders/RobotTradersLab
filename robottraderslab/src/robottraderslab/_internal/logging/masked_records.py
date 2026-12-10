import logging
import re
from collections.abc import Callable, Iterable, Mapping
from typing import Any

_MASK = "***"
_SHORTEST_MASKED_LENGTH = 8
_SECRETS: set[str] = set()
_PATTERNS: list[re.Pattern[str]] = []
_TRACEBACK_FORMATTER = logging.Formatter()

type _RecordArguments = tuple[object, ...] | Mapping[str, object] | None


def mask_secrets(secrets: Iterable[str]) -> None:
    """Add the secrets to those the process masks, in its log records and in `masked`.

    Every log record created from now on reads `***` where a masked secret
    stood, whichever handler formats it: its message becomes an object that
    renders the masked text and takes the record's arguments, and the traceback
    of the exception it carries is rendered at once, masked, as the text a
    formatter appends. The record factory in place stays in use, each record it
    makes being masked after it. A secret stays masked for the life of the
    process.

    Args:
        secrets: The values to mask. One under 8 characters stays readable,
            since so short a value also stands inside ordinary words.
    """
    _SECRETS.update(
        secret for secret in secrets if len(secret) >= _SHORTEST_MASKED_LENGTH
    )
    if not _SECRETS:
        return
    longest_first = sorted(_SECRETS, key=len, reverse=True)
    _PATTERNS[:] = [re.compile("|".join(map(re.escape, longest_first)))]
    create_record = logging.getLogRecordFactory()
    if create_record.__module__ != __name__:
        logging.setLogRecordFactory(_masking(create_record))


def masked(text: str) -> str:
    """Return the text with `***` in place of each secret the process masks."""
    return _PATTERNS[0].sub(_MASK, text) if _PATTERNS else text


class _MaskedMessage:
    """A log message that renders with `***` in place of each masked secret."""

    def __init__(self, message: object, arguments: _RecordArguments) -> None:
        self._message = message
        self._arguments = arguments

    def __repr__(self) -> str:
        if not self._arguments:
            return masked(repr(self._message))
        return masked(f"{self._message!r} with arguments {self._arguments!r}")

    def __str__(self) -> str:
        text = str(self._message)
        if self._arguments:
            text = text % self._arguments
        return masked(text)


def _masking(
    create_record: Callable[..., logging.LogRecord],
) -> Callable[..., logging.LogRecord]:
    def create_masked_record(*args: Any, **kwargs: Any) -> logging.LogRecord:
        record = create_record(*args, **kwargs)
        record.msg = _MaskedMessage(record.msg, record.args)
        record.args = None
        if record.exc_info:
            record.exc_text = masked(
                _TRACEBACK_FORMATTER.formatException(record.exc_info)
            )
        return record

    return create_masked_record
