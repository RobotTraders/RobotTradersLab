import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--require-connectors",
        action="store_true",
        help=(
            "Fail a connector case whose plugin cannot be imported, instead of "
            "skipping it. Read only when the connectors folder is named on the "
            "command line."
        ),
    )
