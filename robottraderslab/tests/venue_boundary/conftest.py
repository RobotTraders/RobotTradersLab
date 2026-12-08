import pytest
from venue_scenario_helpers import Outcomes


@pytest.fixture(scope="module")
def outcomes() -> Outcomes:
    """Each scenario's outcome under each runner, kept for the module's tests.

    Module scope so that the tests reading one scenario under one runner,
    each for its own assertion, share one run of it; an outcome is a record
    of a finished run that no test changes.
    """
    return Outcomes()
