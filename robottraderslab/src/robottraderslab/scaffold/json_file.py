import json
from collections.abc import Callable
from pathlib import Path
from typing import Any


def read_json(path: Path, refuse: Callable[[Path, str], Exception]) -> Any:
    """Return the value of a UTF-8 JSON file, a byte-order mark at its start included.

    Args:
        path: The file to read.
        refuse: Builds the exception to raise from the path and the reason the
            file cannot be read, "is not UTF-8 text" or "is not valid JSON".

    Raises:
        Exception: What `refuse` builds, when the file is not UTF-8 JSON.
    """
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except UnicodeDecodeError as e:
        raise refuse(path, "is not UTF-8 text") from e
    except json.JSONDecodeError as e:
        raise refuse(path, "is not valid JSON") from e
