import logging
from collections.abc import Sequence

from venue_double_helpers import (
    BTC,
    BUY,
    SELL,
    Answer,
    Arrival,
    OrderKind,
    RefusalReason,
    closable_steps,
)
from venue_scenario_helpers import (
    PROFILE_TAGS,
    STEPS_PER_UNIT,
    Booking,
    Cancel,
    EndState,
    Outcome,
    Runner,
    Scenario,
    booking_order,
    in_text_order,
    reorderings,
)

from robottraderslab import Symbol
from robottraderslab_core.engine import StepCount

ORDER_KINDS = frozenset({OrderKind.MARKET, OrderKind.LIMIT, OrderKind.TRIGGER})


def assert_end_state(scenario: Scenario, outcome: Outcome) -> None:
    """Every profile and the venue end holding what the scenario expects.

    A hand-written scenario states its end; one that states none is refused,
    so that a scenario forgetting `end` asserts nothing silently. A generated
    scenario, which states none, is held to `assert_invariants_of_one_run`.
    """
    if scenario.end is None:
        raise AssertionError(
            f"the scenario states no end, so its end cannot be checked: {scenario!r}"
        )
    expected = EndState(
        shares={tag: float(scenario.end.shares.get(tag, 0)) for tag in PROFILE_TAGS},
        venue=float(scenario.end.venue),
        resting=in_text_order(scenario.end.resting),
    )
    if outcome.end_state() != expected:
        raise AssertionError(
            f"the cycle ended on {outcome.end_state()}, expected {expected}; "
            f"the venue received {outcome.sent()}"
        )


def assert_sends(scenario: Scenario, outcome: Outcome) -> None:
    """The venue received from each profile the orders the scenario expects, in that order."""
    if scenario.sends is None:
        return
    expected = {tag: list(sends) for tag, sends in scenario.sends.items()}
    if outcome.sends() != expected:
        raise AssertionError(
            f"the venue received {outcome.sends()} from the profiles, expected "
            f"{expected}"
        )


def assert_precedences(scenario: Scenario, outcome: Outcome) -> None:
    """The venue judged every order of each first profile of a precedence before every order of its second."""
    for first, second in scenario.precedences:
        if not outcome.judged_before(first, second):
            raise AssertionError(
                f"the venue did not judge every order of {first} before every "
                f"order of {second}: it judged {_in_judging_order(outcome)}"
            )


def assert_no_position_refusal(outcome: Outcome) -> None:
    """INV-1: the venue refused no reduce-only order for the position it closes."""
    for refusal in outcome.refusals:
        if refusal.reason is RefusalReason.POSITION:
            raise AssertionError(
                f"the venue refused {refusal.arrival}: it {refusal.reason}"
            )


def assert_reducing_accepted(scenario: Scenario, outcome: Outcome) -> None:
    """INV-2: the venue accepted every order of a profile booking exits only that reduced its position when judged.

    It reads the orders of the profiles that book exits only, reduce-only or
    plain, each against the position the venue judged it against.
    """
    exiting = _exiting_tags(scenario.members())
    for refusal in outcome.refusals:
        arrival = refusal.arrival
        if (
            arrival.tag in exiting
            and arrival.judged_held_steps is not None
            and closable_steps(arrival.side, arrival.judged_held_steps) > 0
        ):
            raise AssertionError(
                f"the venue refused {arrival}, which reduced its position when "
                f"judged: it {refusal.reason}"
            )


def assert_nothing_plain_could_reduce(scenario: Scenario, outcome: Outcome) -> None:
    """INV-3: no plain market order of a profile booking exits only met a position it closes.

    It reads the market orders of the profiles that book exits only, each
    against the position the venue held when it arrived; a resting order
    executes only once a later price reaches it, so its arrival meets no
    position.
    """
    exiting = _exiting_tags(scenario.members())
    for arrival in outcome.arrivals:
        if (
            not arrival.reduce_only
            and arrival.kind is OrderKind.MARKET
            and not arrival.resend
            and arrival.tag in exiting
            and closable_steps(arrival.side, arrival.held_steps) > 0
        ):
            raise AssertionError(
                f"{arrival} went plain while the venue held a position it closes"
            )


def assert_plain_exits_whole(scenario: Scenario, outcome: Outcome) -> None:
    """INV-4: with free margin, the position in place and every entry scripted to fill whole, each profile whose exits are all booked without reduce-only ends at its share less what they booked.

    It holds each profile that books exits only, none of them reduce-only
    and none resting, to its share less what its exits booked: the quantity
    of an exit of a stated size, the share the profile held for
    `close_tracked_position`. It asserts nothing without free margin, with
    the position taken off the venue or unreadable, with an answer other than
    a whole fill scripted for a tag, or where the engine caps every exit of
    the symbol to what reduces the position: a symbol whose fills the
    tracker cannot anchor, or a symbol in exit-only mode.
    """
    if not _executes_plain_exits_whole(scenario):
        return
    for tag in _plain_exiting_tags(scenario.members()):
        held_steps = scenario.held.get(tag, 0) * STEPS_PER_UNIT
        booked_steps = scenario.booked_exit_steps(tag)
        expected_steps = (
            held_steps - booked_steps if held_steps > 0 else held_steps + booked_steps
        )
        if outcome.shares.get(tag, 0) != expected_steps:
            raise AssertionError(
                f"{tag} ends on {outcome.shares.get(tag, 0)} steps, expected "
                f"{expected_steps}: its exits booked {booked_steps} steps without "
                f"reduce-only; the venue received {outcome.sent()}"
            )


def assert_conserved(scenario: Scenario, outcome: Outcome) -> None:
    """INV-5: the shares add up to the venue's position, and no exit moves the venue beyond what it booked.

    The profiles' shares and what no profile owns add up to the venue's
    position; and for each profile that books exits only, the steps its
    accepted orders moved the venue by on its closing side do not exceed what
    its exits booked: the quantity of an exit of a stated size, the share the
    profile held for `close_tracked_position`.
    """
    owned = sum(outcome.shares.values())
    if owned + outcome.unowned_steps != outcome.venue_steps:
        raise AssertionError(
            f"the profiles hold {dict(outcome.shares)} steps and no profile "
            f"{outcome.unowned_steps}, the venue {outcome.venue_steps}; "
            f"the venue received {outcome.sent()}"
        )
    for tag in _exiting_tags(scenario.members()):
        booked_steps = scenario.booked_exit_steps(tag)
        moved_steps = _closing_steps_moved(scenario, outcome, tag)
        if moved_steps > booked_steps:
            raise AssertionError(
                f"the orders of {tag} moved the venue by {moved_steps} steps on "
                f"its closing side, above the {booked_steps} its exits booked; "
                f"the venue received {outcome.sent()}"
            )


async def assert_listing_independent(scenario: Scenario, run: Runner) -> None:
    """INV-6: every order of the scenario's bookings, and of each batch's members, ends in one state."""
    end_states = [
        (booking_order(listed), (await run(listed)).end_state())
        for listed in (scenario, *reorderings(scenario))
    ]
    if len({repr(end_state) for _, end_state in end_states}) > 1:
        raise AssertionError(
            f"the end state depends on the booking order: {end_states}"
        )


async def assert_listing_ends_alike(
    scenario: Scenario, listed: Scenario, outcome: Outcome, run: Runner
) -> None:
    """INV-6 on one listing: the scenario `listed` under another order of its bookings or of a batch's members ends where `outcome`, the scenario's own under `run`, ended."""
    if listed.bookings == scenario.bookings:
        return
    listed_end = (await run(listed)).end_state()
    if listed_end != outcome.end_state():
        raise AssertionError(
            f"the end state depends on the booking order: booked "
            f"{booking_order(scenario)} it ends on {outcome.end_state()}, booked "
            f"{booking_order(listed)} on {listed_end}"
        )


def assert_parity(scenario: Scenario, backtest: Outcome, live: Outcome) -> None:
    """INV-7: both runners delivered the same arrivals on each symbol in the same order, made the same fills of resting orders, had the venue cancel the same resting orders under the lock, met the scenario's precedences and ended in the same state.

    Each symbol's arrivals are compared exactly, in arrival order: each by
    the booking it came from, its profile, side, size, reduce-only flag,
    kind, the price it rests at, the prices of its stop-loss and
    take-profit, and whether it was a resend. Two bookings the strategy left free to
    reach the venue together, through `after=()` or through a named `after`
    that leaves the other out, are held to one order all the same, so a live
    cycle that sends them in another order than the backtest fails.
    """
    backtest_arrivals = _arrivals_by_symbol(backtest)
    live_arrivals = _arrivals_by_symbol(live)
    if backtest_arrivals != live_arrivals:
        raise AssertionError(
            f"the backtest delivered {backtest_arrivals}, the live cycle "
            f"{live_arrivals}"
        )
    if backtest.candle_fills != live.candle_fills:
        raise AssertionError(
            f"the backtest's later candles filled {list(backtest.candle_fills)}, "
            f"the live cycle's {list(live.candle_fills)}"
        )
    if backtest.released != live.released:
        raise AssertionError(
            f"the venue cancelled {list(backtest.released)} under the lock in the "
            f"backtest, {list(live.released)} in the live cycle"
        )
    assert_precedences(scenario, backtest)
    assert_precedences(scenario, live)
    if backtest.end_state() != live.end_state():
        raise AssertionError(
            f"the backtest ended on {backtest.end_state()}, the live cycle on "
            f"{live.end_state()}"
        )


def assert_scenario_delivered(scenario: Scenario, outcome: Outcome) -> None:
    """The end state, each profile's orders where given, the precedences, INV-3 and INV-5."""
    assert_end_state(scenario, outcome)
    assert_sends(scenario, outcome)
    assert_precedences(scenario, outcome)
    assert_nothing_plain_could_reduce(scenario, outcome)
    assert_conserved(scenario, outcome)


def assert_invariants_of_one_run(scenario: Scenario, outcome: Outcome) -> None:
    """INV-1 unless the position was taken off the venue or could not be read, INV-2 without free margin, INV-3, INV-4 and INV-5."""
    if not (
        scenario.venue.position_gone_before_first_order
        or scenario.venue.positions_unreadable
    ):
        assert_no_position_refusal(outcome)
    if scenario.venue.no_free_margin:
        assert_reducing_accepted(scenario, outcome)
    assert_nothing_plain_could_reduce(scenario, outcome)
    assert_plain_exits_whole(scenario, outcome)
    assert_conserved(scenario, outcome)


def assert_no_reducing_order_refused(scenario: Scenario, outcome: Outcome) -> None:
    """INV-1, and INV-2 under no free margin."""
    assert_no_position_refusal(outcome)
    if scenario.venue.no_free_margin:
        assert_reducing_accepted(scenario, outcome)


def assert_refused_exits_logged_at_error(scenario: Scenario, outcome: Outcome) -> None:
    """Each refused order of a profile booking only exits has a record at ERROR or above naming its profile's tag and the venue's answer."""
    exiting = _exiting_tags(scenario.members())
    errors = [
        record.getMessage()
        for record in outcome.records
        if record.levelno >= logging.ERROR
    ]
    for refusal in outcome.refusals:
        if refusal.arrival.tag in exiting and not any(
            str(refusal.arrival.tag) in message and refusal.answer in message
            for message in errors
        ):
            raise AssertionError(
                f"no ERROR record names the refused {refusal.arrival}; ERROR "
                f"records: {errors}"
            )


def _executes_plain_exits_whole(scenario: Scenario) -> bool:
    options = scenario.venue
    return (
        not options.no_free_margin
        and not options.position_gone_before_first_order
        and not options.positions_unreadable
        and all(answer is Answer.FILLS for answer in options.answers.values())
        and scenario.unreported == 0
        and not scenario.restricted_to_exits
    )


def _plain_exiting_tags(bookings: Sequence[Booking | Cancel]) -> set[str]:
    return {
        tag
        for tag in _exiting_tags(bookings)
        if not any(
            isinstance(booking, Booking) and (booking.reduce_only or booking.rests)
            for booking in bookings
            if booking.tag == tag
        )
    }


def _closing_steps_moved(scenario: Scenario, outcome: Outcome, tag: str) -> StepCount:
    closing_side = SELL if scenario.held.get(tag, 0) > 0 else BUY
    refused = {refusal.arrival for refusal in outcome.refusals}
    return sum(
        arrival.steps
        for arrival in outcome.arrivals
        if arrival.tag == tag
        and arrival.symbol == BTC
        and arrival.kind in ORDER_KINDS
        and arrival.side is closing_side
        and arrival.judged_as is not None
        and arrival not in refused
    )


def _arrivals_by_symbol(outcome: Outcome) -> dict[Symbol, list[str]]:
    arrivals: dict[Symbol, list[str]] = {}
    for arrival in outcome.arrivals:
        arrivals.setdefault(arrival.symbol, []).append(_delivered(arrival))
    return arrivals


def _delivered(arrival: Arrival) -> str:
    units = arrival.steps / STEPS_PER_UNIT
    flag = "reduce-only" if arrival.reduce_only else "plain"
    resent = ", resent" if arrival.resend else ""
    prices = "".join(
        f" {name} {value:g}"
        for name, value in (
            ("at", arrival.price),
            ("stop-loss", arrival.stop_loss),
            ("take-profit", arrival.take_profit),
        )
        if value is not None
    )
    return (
        f"{arrival.booking} ({arrival.tag}): {arrival.side} {units:g} {flag} "
        f"{arrival.kind}{prices}{resent}"
    )


def _exiting_tags(bookings: Sequence[Booking | Cancel]) -> set[str]:
    booking_tags = {booking.tag for booking in bookings}
    return {
        tag
        for tag in booking_tags
        if all(booking.is_exit for booking in bookings if booking.tag == tag)
    }


def _in_judging_order(outcome: Outcome) -> list[str | None]:
    judged = sorted(
        (arrival for arrival in outcome.arrivals if arrival.judged_as is not None),
        key=lambda arrival: arrival.judged_as or 0,
    )
    return [arrival.tag for arrival in judged]
