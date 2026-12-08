import json
import logging
from pathlib import Path
from typing import Any

from robottraderslab._internal import replace_json, tool_file

logger = logging.getLogger(__name__)

_MEMORY_SUFFIX = ".memory.json"
_VERSION = 1
_VERSION_KEY = "version"
_MEMORY_KEY = "memory"


def memory_file(config_file: Path) -> Path:
    """Return where the bot keeps what its strategy remembers between cycles.

    The file sits in the `.rtlab` folder beside the configuration file.
    """
    return tool_file(config_file, _MEMORY_SUFFIX)


def read_memory(path: Path) -> dict[str, Any]:
    """Read what the strategy left in the memory file, empty when it holds nothing usable.

    A missing file is the bot's first cycle and logs at DEBUG. A file that cannot
    be read, cannot be parsed, holds no memory or is of another version logs a
    WARNING naming the file; the next write replaces it.
    """
    try:
        stored = json.loads(path.read_text())
    except FileNotFoundError:
        logger.debug("No strategy memory at `%s`, starting empty", path)
        return {}
    except (OSError, ValueError) as e:
        logger.warning("Starting with an empty strategy memory, `%s`: %s", path, e)
        return {}
    memory = _memory_of(stored)
    if memory is None:
        logger.warning(
            "Starting with an empty strategy memory, `%s` is not a version %d memory file",
            path,
            _VERSION,
        )
        return {}
    return memory


def write_memory(path: Path, memory: dict[str, Any]) -> None:
    """Replace the memory file with the memory, creating its folder when missing.

    A reader meets the previous file or the new one whole, never part of one. A
    write that fails, or a memory that is not JSON, logs an ERROR naming the file
    and leaves the previous file in place.
    """
    try:
        replace_json(path, {_VERSION_KEY: _VERSION, _MEMORY_KEY: memory})
    except (OSError, TypeError, ValueError) as e:
        logger.error("Cannot write the strategy memory `%s`: %s", path, e)


def _memory_of(stored: Any) -> dict[str, Any] | None:
    if not isinstance(stored, dict) or stored.get(_VERSION_KEY) != _VERSION:
        return None
    memory = stored.get(_MEMORY_KEY)
    return memory if isinstance(memory, dict) else None
