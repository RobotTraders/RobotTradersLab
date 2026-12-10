import io
import logging
from typing import Any

import httpx
import pytest

from robottraderslab._internal import mask_secrets, masked

_WEBHOOK = "https://discord.example/api/webhooks/99/fake-token-99"

logger = logging.getLogger("a.library")


@pytest.fixture(autouse=True)
def _records_captured_from_info(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)


@pytest.fixture
def refused_post() -> httpx.HTTPStatusError:
    response = httpx.Response(404, request=httpx.Request("POST", _WEBHOOK))
    with pytest.raises(httpx.HTTPStatusError) as refusal:
        response.raise_for_status()
    return refusal.value


def test_a_secret_in_what_a_message_is_formatted_from(caplog):
    mask_secrets([_WEBHOOK])

    logger.info("HTTP Request: %s %s", "POST", httpx.URL(_WEBHOOK))

    assert caplog.messages == ["HTTP Request: POST ***"]


def test_a_secret_in_a_message_that_is_no_text(caplog, refused_post):
    mask_secrets([_WEBHOOK])

    logger.error(refused_post)

    assert caplog.messages == [
        "Client error '404 Not Found' for url '***'\n"
        "For more information check: "
        "https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/404"
    ]


def test_a_secret_in_the_arguments_a_message_names(caplog):
    mask_secrets([_WEBHOOK])

    logger.info("Posting to %(url)s", {"url": _WEBHOOK})

    assert caplog.messages == ["Posting to ***"]


def test_a_secret_a_traceback_shows_outside_the_exception_message(caplog):
    mask_secrets([_WEBHOOK])
    refusals = ExceptionGroup("Two posts failed", [OSError(2, "No file", _WEBHOOK)])
    refusals.add_note(f"last tried {_WEBHOOK}")

    logger.error("The posts failed", exc_info=refusals)

    assert "fake-token-99" not in caplog.text
    assert "No file: '***'" in caplog.text
    assert "last tried ***" in caplog.text


def test_the_exception_a_record_carries_is_left_as_raised(caplog, refused_post):
    mask_secrets([_WEBHOOK])

    logger.error("The post failed", exc_info=refused_post)

    assert _WEBHOOK in str(refused_post)


def test_an_exception_asked_for_where_none_is_being_handled(caplog):
    mask_secrets([_WEBHOOK])

    logger.error("Nothing was raised", exc_info=True)

    assert caplog.messages == ["Nothing was raised"]


def test_a_message_its_arguments_cannot_fill(capsys):
    mask_secrets([_WEBHOOK])
    short_of_an_argument = logger.makeRecord(
        logger.name,
        logging.ERROR,
        "poster.py",
        1,
        "Posting %s to %s",
        (_WEBHOOK,),
        None,
    )

    logging.StreamHandler().handle(short_of_an_argument)

    reported = capsys.readouterr().err
    assert "fake-token-99" not in reported
    assert "'Posting %s to %s' with arguments ('***',)" in reported


def test_a_message_its_handler_cannot_write(capsys):
    mask_secrets([_WEBHOOK])
    closed_stream = io.StringIO()
    closed_stream.close()
    unwritten = logger.makeRecord(
        logger.name, logging.ERROR, "poster.py", 1, f"Posting to {_WEBHOOK}", (), None
    )

    logging.StreamHandler(closed_stream).handle(unwritten)

    reported = capsys.readouterr().err
    assert "fake-token-99" not in reported
    assert "Message: 'Posting to ***'" in reported


@pytest.mark.parametrize(
    ("value", "written"),
    [("fake-99", "Sent with fake-99"), ("fake-999", "Sent with ***")],
    ids=["seven_characters", "eight_characters"],
)
def test_the_shortest_value_masked(caplog, value, written):
    mask_secrets([value])

    logger.warning("Sent with %s", value)

    assert caplog.messages == [written]


def test_a_secret_holding_another_secret(caplog):
    mask_secrets(
        [
            "fake-token",
            "fake-token-9",
            "fake-token-99",
            "fake-token-99-",
            "fake-token-99-w",
            "fake-token-99-wh",
            "fake-token-99-who",
            "fake-token-99-whol",
            "fake-token-99-whole",
        ]
    )

    logger.warning("Sent with fake-token-99-whole")

    assert caplog.messages == ["Sent with ***"]


def test_a_secret_of_characters_a_pattern_reads_as_its_own(caplog):
    mask_secrets(["fake+key(99)?"])

    logger.warning("Signed with fake+key(99)? and fakeekey99")

    assert caplog.messages == ["Signed with *** and fakeekey99"]


def test_the_secrets_of_an_earlier_call_stay_masked(caplog):
    mask_secrets([_WEBHOOK])

    mask_secrets(["fake-key-99"])
    logger.warning("Posting to %s with fake-key-99", _WEBHOOK)

    assert caplog.messages == ["Posting to *** with ***"]


def test_a_record_factory_set_before_the_mask_still_makes_the_records(caplog):
    def stamped_record(*args: Any, **kwargs: Any) -> logging.LogRecord:
        record = logging.LogRecord(*args, **kwargs)
        record.trace_id = "trace-99"
        return record

    logging.setLogRecordFactory(stamped_record)

    mask_secrets([_WEBHOOK])
    logger.warning("Posting to %s", _WEBHOOK)

    (record,) = caplog.records
    assert record.trace_id == "trace-99"
    assert record.getMessage() == "Posting to ***"


def test_a_second_call_wraps_the_record_factory_once():
    mask_secrets([_WEBHOOK])
    masking_factory = logging.getLogRecordFactory()

    mask_secrets(["fake-key-99"])

    assert logging.getLogRecordFactory() is masking_factory


def test_a_text_masked_outside_a_log_record():
    mask_secrets([_WEBHOOK])

    assert masked(f"Error: cannot reach {_WEBHOOK}") == "Error: cannot reach ***"


def test_a_text_with_no_secret_masked_yet():
    assert masked(f"Error: cannot reach {_WEBHOOK}") == (
        f"Error: cannot reach {_WEBHOOK}"
    )
