from functools import partial

import pytest
from hypothesis import given
from hypothesis import strategies as st
from venue_double_helpers import Judging
from venue_invariant_helpers import (
    assert_invariants_of_one_run,
    assert_listing_ends_alike,
    assert_parity,
)
from venue_scenario_helpers import (
    Outcome,
    Scenario,
    run_in_backtest,
    run_in_live_cycles,
)
from venue_scenario_strategies import (
    known_parity_failures,
    reorderings,
    scenarios,
    unless_a_known_failure,
)

run_in_live_cycles_judged_in_reverse = partial(
    run_in_live_cycles, judging=Judging.IN_REVERSE
)


@pytest.mark.looptime
@given(scenario=scenarios(), draws=st.data())
async def test_a_generated_cycle_holds_the_invariants(scenario, draws):
    listed = draws.draw(reorderings(scenario))

    runs = (
        await run_in_backtest(scenario),
        await run_in_live_cycles(scenario),
        await run_in_live_cycles_judged_in_reverse(scenario),
    )

    await _holds_the_invariants_but_parity(scenario, listed, runs)
    await unless_a_known_failure(
        partial(_holds_parity, scenario, runs),
        scenario,
        listed,
        excusing=known_parity_failures,
    )


async def _holds_the_invariants_but_parity(
    scenario: Scenario, listed: Scenario, runs: tuple[Outcome, Outcome, Outcome]
) -> None:
    backtest, live, live_judged_in_reverse = runs
    assert_invariants_of_one_run(scenario, backtest)
    assert_invariants_of_one_run(scenario, live)
    assert_invariants_of_one_run(scenario, live_judged_in_reverse)
    await assert_listing_ends_alike(scenario, listed, backtest, run_in_backtest)
    await assert_listing_ends_alike(scenario, listed, live, run_in_live_cycles)


async def _holds_parity(
    scenario: Scenario, runs: tuple[Outcome, Outcome, Outcome]
) -> None:
    backtest, live, live_judged_in_reverse = runs
    assert_parity(scenario, backtest, live)
    assert_parity(scenario, backtest, live_judged_in_reverse)
