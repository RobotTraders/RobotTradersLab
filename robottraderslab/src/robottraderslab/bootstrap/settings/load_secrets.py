import logging
import tomllib
from collections.abc import Iterable, Iterator
from itertools import chain
from pathlib import Path
from typing import Any

from pydantic import SecretStr

from robottraderslab._internal import mask_secrets
from robottraderslab.exceptions import BotCriticalError

type SecretsByName = dict[str, dict[str, Any]]

logger = logging.getLogger(__name__)

SECRET_REFERENCE_KEY = "secret_name"  # nosec B105
_EXCHANGE_KEY = "exchange"


def load_secrets(secrets_file: str | Path | None) -> SecretsByName:
    """Read the credentials a bot keeps out of its config file.

    A copy of the example `rtlab init live` laid out, with no entry in it yet,
    starts a bot with no credentials, the same as a file never written.

    Every text an entry holds, at any depth, is masked in what the process
    logs from then on, whichever library writes it, and in what `masked`
    returns: a plugin holds its secret in the clear once it is built, so a
    library it calls can still write one. An entry's `name` and `exchange`
    are no secrets and stay readable, and so does a text under 8 characters.
    Each log record of the process then carries its message as an object
    that renders the masked text, with no arguments of its own, and the
    traceback of its exception already rendered.
    """
    if secrets_file is None:
        return {}

    logger.debug(f"Loading secrets from `{secrets_file}`")

    secrets_path = Path(secrets_file)
    if not secrets_path.exists():
        logger.error(
            f"Secrets file {secrets_file} not found; "
            "correct `secrets_file` or create that file"
        )
        return {}

    with open(secrets_path, "rb") as f:
        raw_secrets = tomllib.load(f)

    if not raw_secrets.get("secrets"):
        logger.debug("No secrets declared in `%s`", secrets_file)
        return {}

    secrets_by_name = _named_secrets(raw_secrets["secrets"])

    mask_secrets(
        chain.from_iterable(_secret_texts(entry) for entry in secrets_by_name.values())
    )
    logger.debug("Secrets declared: %s", sorted(secrets_by_name))

    return secrets_by_name


def reveal_secrets(config: dict[str, Any]) -> dict[str, Any]:
    """Read a masked secret back for the plugin being built.

    A secret stays masked everywhere else, so a log line, a report or a
    traceback cannot render one, and a value is read only here and for the
    mask `load_secrets` sets on the log.
    """
    return {
        key: value.get_secret_value() if isinstance(value, SecretStr) else value
        for key, value in config.items()
    }


def resolve_secret_references(
    configs: dict[str, dict[str, Any]], secrets_by_name: SecretsByName
) -> dict[str, dict[str, Any]]:
    """Merge referenced secrets into config blocks.

    A block opts in by setting ``secret_name`` to the name of a ``[[secrets]]``
    entry; that entry's fields are merged in and win on conflict. Blocks without
    ``secret_name`` are returned unchanged.

    Args:
        configs: Mapping of block name to its raw config.

    Raises:
        BotCriticalError: If a block references a secret name that is not defined.
    """
    return {
        name: _merge_referenced_secret(name, config, secrets_by_name)
        for name, config in configs.items()
    }


def _named_secrets(secret_entries: Iterable[dict[str, Any]]) -> SecretsByName:
    secrets_by_name: SecretsByName = {}
    for secret in secret_entries:
        name = secret.get("name")
        if not name:
            raise BotCriticalError(
                "Secret without a name found (missing or empty). "
                "Please ensure all secrets have a unique `name` field."
            )
        secret_copy = {
            key: SecretStr(value)
            if isinstance(value, str) and key != _EXCHANGE_KEY
            else value
            for key, value in secret.items()
            if key != "name"
        }
        if secrets_by_name.setdefault(name, secret_copy) is not secret_copy:
            raise BotCriticalError(
                f"Duplicate secret name found: `{name}`. "
                "Please ensure all secrets have a unique `name` field."
            )
    return secrets_by_name


def _secret_texts(entry: dict[str, Any]) -> Iterator[str]:
    return chain.from_iterable(
        _texts(value) for key, value in entry.items() if key != _EXCHANGE_KEY
    )


def _texts(value: Any) -> Iterator[str]:
    if isinstance(value, SecretStr):
        yield value.get_secret_value()
    elif isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        yield from chain.from_iterable(map(_texts, value.values()))
    elif isinstance(value, list):
        yield from chain.from_iterable(map(_texts, value))


def _merge_referenced_secret(
    name: str, config: dict[str, Any], secrets_by_name: SecretsByName
) -> dict[str, Any]:
    secret_name = config.get(SECRET_REFERENCE_KEY)
    if secret_name is None:
        return dict(config)

    if secret_name not in secrets_by_name:
        raise BotCriticalError(
            f"`{name}` references secret `{secret_name}`, "
            "which is not defined in the secrets file."
        )

    referenced = {
        key: value for key, value in config.items() if key != SECRET_REFERENCE_KEY
    }
    return {**referenced, **secrets_by_name[secret_name]}
