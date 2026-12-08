import json
from pathlib import Path
from typing import Any

from .json_file import read_json

_SETTINGS_FILE = Path(".claude", "settings.json")
_PERMISSIONS = "permissions"
_DENY = "deny"
_DENY_RULE = "Read(secrets.toml)"
_EQUIVALENT_RULES = (_DENY_RULE, "Read(**/secrets.toml)")
_REFUSAL = "{path} {reason}, so the deny rule {rule} was not added; fix it, then rerun"


class ClaudeSettingsError(Exception):
    """Raised when the project's Claude settings file cannot take the deny rule."""


def deny_secrets_file(project: Path) -> None:
    """Make the project's Claude settings deny reading `secrets.toml` and report what was done.

    The rule `Read(secrets.toml)` joins `permissions.deny` of `.claude/settings.json`,
    which is created when missing; a file already holding the rule, or the equivalent
    `Read(**/secrets.toml)`, is left as it is and every other key and value of the
    file is kept.

    Args:
        project: The project folder.

    Raises:
        ClaudeSettingsError: If the file is not UTF-8 JSON holding an object, its
            `permissions` is not an object or its `permissions.deny` is not a list,
            or it cannot be written.
    """
    settings_file = project / _SETTINGS_FILE
    existed = settings_file.is_file()
    settings = _read_settings(settings_file) if existed else {}
    deny = settings.setdefault(_PERMISSIONS, {}).setdefault(_DENY, [])
    if any(rule in deny for rule in _EQUIVALENT_RULES):
        print(f"{settings_file} already holds the deny rule {_DENY_RULE}")
        return
    deny.append(_DENY_RULE)
    _write_settings(settings_file, settings)
    if existed:
        print(f"Added the deny rule {_DENY_RULE} to {settings_file}")
    else:
        print(f"Wrote {settings_file} with the deny rule {_DENY_RULE}")


def _read_settings(settings_file: Path) -> dict[str, Any]:
    settings = read_json(settings_file, _refused)
    if not isinstance(settings, dict):
        raise _refused(settings_file, "does not hold a JSON object")
    permissions = settings.get(_PERMISSIONS, {})
    if not isinstance(permissions, dict):
        raise _refused(
            settings_file, f"holds a {_PERMISSIONS} entry that is not an object"
        )
    if not isinstance(permissions.get(_DENY, []), list):
        raise _refused(
            settings_file, f"holds a {_PERMISSIONS}.{_DENY} entry that is not a list"
        )
    return settings


def _write_settings(settings_file: Path, settings: dict[str, Any]) -> None:
    text = json.dumps(settings, indent=2, ensure_ascii=False) + "\n"
    try:
        settings_file.parent.mkdir(parents=True, exist_ok=True)
        settings_file.write_text(text, encoding="utf-8", newline="\n")
    except OSError as e:
        raise _refused(settings_file, f"cannot be written ({e.strerror})") from e


def _refused(settings_file: Path, reason: str) -> ClaudeSettingsError:
    return ClaudeSettingsError(
        _REFUSAL.format(path=settings_file, reason=reason, rule=_DENY_RULE)
    )
