import json
import logging
from pathlib import Path

import pytest

from robottraderslab.bootstrap import load_secrets
from robottraderslab.exceptions import BotCriticalError
from robottraderslab.scaffold.workspace import lay_out_workspace

_TEST_DIR = Path(__file__).parent


def test_load_secrets():
    secrets = load_secrets(_TEST_DIR / "secrets.toml")

    assert len(secrets) == 2
    assert secrets["secret-1"]["anything"].get_secret_value() == "value-1"
    assert secrets["secret-2"]["anythingelse"].get_secret_value() == "value-2"


def test_a_loaded_secret_rendered_anywhere():
    secrets = load_secrets(_TEST_DIR / "secrets.toml")

    secret = secrets["secret-1"]["anything"]

    assert str(secret) == "**********"
    assert "value-1" not in repr(secrets)
    assert "value-1" not in json.dumps(secrets, default=str)


def test_the_texts_of_the_loaded_entries_are_masked_in_the_log(tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    secrets_file = tmp_path / "creds.toml"
    secrets_file.write_text(
        '[[secrets]]\nname = "a-venue-99"\nexchange = "hyperliquid"\n'
        'api_key = "fake-key-99"\nsub_account = 123456789\n'
        'headers = { Authorization = "Bearer fake-99" }\n'
        'backup_keys = ["fake-backup-99"]\n'
    )

    load_secrets(secrets_file)
    logging.getLogger("a.library").warning(
        "hyperliquid refused a-venue-99 123456789: "
        "fake-key-99, Bearer fake-99, fake-backup-99"
    )

    assert caplog.messages == [
        "hyperliquid refused a-venue-99 123456789: ***, ***, ***"
    ]


def test_load_secrets_with_duplicates():
    with pytest.raises(
        BotCriticalError, match="Duplicate secret name found: `secret-1`"
    ):
        load_secrets(_TEST_DIR / "secrets_with_duplicates.toml")


def test_load_secret_no_name():
    with pytest.raises(
        BotCriticalError,
        match="Secret without a name found \\(missing or empty\\)",
    ):
        load_secrets(_TEST_DIR / "secret_no_name.toml")


def test_the_exchange_a_secret_carries_is_not_masked(tmp_path):
    toml_file = tmp_path / "secrets.toml"
    toml_file.write_text(
        '[[secrets]]\nname = "acct"\nexchange = "bitget"\napi_key = "a-real-key"\n'
    )

    secrets = load_secrets(toml_file)

    assert secrets["acct"]["exchange"] == "bitget"
    assert secrets["acct"]["api_key"].get_secret_value() == "a-real-key"


def test_a_named_but_missing_secrets_file_is_an_error_naming_the_fix_and_yields_nothing(
    tmp_path, caplog, logged_once
):
    missing = tmp_path / "absent-secrets.toml"

    with caplog.at_level(logging.WARNING):
        secrets = load_secrets(missing)

    assert secrets == {}
    record = logged_once("not found")
    assert record.levelno == logging.ERROR
    assert record.getMessage().endswith("; correct `secrets_file` or create that file")


def test_a_laid_out_secrets_example_yields_nothing_without_a_warning(tmp_path, caplog):
    laid_out = lay_out_workspace(tmp_path)

    with caplog.at_level(logging.DEBUG):
        secrets = load_secrets(laid_out[0])

    assert secrets == {}
    assert [
        record.levelno for record in caplog.records if "declared" in record.message
    ] == [logging.DEBUG]
