from collections import Counter

import pytest
from hypothesis import find, given, settings
from hypothesis import strategies as st
from test_found_by_generation_at_the_venue import (
    ENTRY_AFTER_A_CLOSE_MOVED_AHEAD_OF_AN_ENTRY_RESENT,
    EXIT_AFTER_NOTHING_BESIDE_AN_EXIT_BEHIND_ANOTHER,
)
from venue_double_helpers import BUY, SELL, Answer, FillsPart, VenueOptions
from venue_scenario_helpers import (
    PROFILE_TAGS,
    STEPS_PER_UNIT,
    A,
    B,
    Batch,
    Booking,
    C,
    Cancel,
    D,
    E,
    Scenario,
    closes,
    exits,
    market_entry,
)
from venue_scenario_strategies import (
    booking_sent_beside_an_earlier_booking_it_leaves_out,
    known_parity_failures,
    reorderings,
    scenarios,
    unless_a_known_failure,
)

GENERATOR_SETTINGS = settings(max_examples=200)
FIVE_PROFILES = 5
A_EXIT = "a exit"
ENTRIES_ONE_BOOKED_BESIDE_A_WAITING_ENTRY = Scenario(
    held={},
    bookings=(
        market_entry(A, BUY, 1),
        market_entry(A, BUY, 1),
        market_entry(A, BUY, 1, after=()),
    ),
)
TWO_EXITS_EACH_WITHIN_THE_VENUE = Scenario(
    held={A: 1, B: 1}, bookings=(exits(A, 1), exits(B, 1))
)
NAMES_A_SCENARIO_IS_WRITTEN_WITH = {
    "A": A,
    "B": B,
    "C": C,
    "D": D,
    "E": E,
    "BUY": BUY,
    "SELL": SELL,
    "Answer": Answer,
    "Batch": Batch,
    "FillsPart": FillsPart,
    "Scenario": Scenario,
    "VenueOptions": VenueOptions,
    "closes": closes,
    "exits": exits,
    "market_entry": market_entry,
}


def test_five_profiles_may_book_in_one_cycle():
    scenario = find(scenarios(), _books_every_profile, settings=GENERATOR_SETTINGS)

    assert len(_booking_tags(scenario)) == FIVE_PROFILES


@GENERATOR_SETTINGS
@given(scenarios())
def test_each_profile_books_exits_or_entries(scenario):
    members = scenario.members()

    assert not _tags(members, is_exit=True) & _tags(members, is_exit=False)


@GENERATOR_SETTINGS
@given(scenarios())
def test_only_a_profile_holding_a_share_books_exits(scenario):
    exiting = _tags(scenario.members(), is_exit=True)

    assert exiting <= scenario.held.keys()


@GENERATOR_SETTINGS
@given(scenarios())
def test_a_profile_exits_no_more_than_its_share(scenario):
    exiting = _tags(scenario.members(), is_exit=True)

    assert all(
        scenario.booked_exit_steps(tag) <= abs(scenario.held[tag]) * STEPS_PER_UNIT
        for tag in exiting
    )


@GENERATOR_SETTINGS
@given(scenarios())
def test_the_members_of_a_batch_are_of_different_profiles(scenario):
    batches = [booked for booked in scenario.bookings if isinstance(booked, Batch)]

    assert all(
        len({order.tag for order in batch.orders}) == len(batch.orders)
        for batch in batches
    )


@GENERATOR_SETTINGS
@given(scenarios())
def test_a_booking_waits_only_on_an_earlier_booking(scenario):
    assert _labels_booked_before_their_waiters(scenario)


@GENERATOR_SETTINGS
@given(scenarios())
def test_a_generated_scenario_prints_as_the_call_that_rebuilds_it(scenario):
    rebuilt = eval(repr(scenario), NAMES_A_SCENARIO_IS_WRITTEN_WITH)

    assert rebuilt == scenario


@GENERATOR_SETTINGS
@given(draws=st.data())
def test_a_reordering_keeps_each_label_before_its_waiters(draws):
    scenario = draws.draw(scenarios())

    listed = draws.draw(reorderings(scenario))

    assert _labels_booked_before_their_waiters(listed)


@GENERATOR_SETTINGS
@given(draws=st.data())
def test_a_reordering_books_the_same_orders(draws):
    scenario = draws.draw(scenarios())

    listed = draws.draw(reorderings(scenario))

    assert Counter(listed.members()) == Counter(scenario.members())


def test_entries_one_booked_beside_a_waiting_entry_are_excused():
    assert booking_sent_beside_an_earlier_booking_it_leaves_out(
        ENTRIES_ONE_BOOKED_BESIDE_A_WAITING_ENTRY
    )
    assert booking_sent_beside_an_earlier_booking_it_leaves_out in (
        known_parity_failures()
    )


@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(
            EXIT_AFTER_NOTHING_BESIDE_AN_EXIT_BEHIND_ANOTHER,
            id="an exit after nothing beside an exit that waits",
        ),
        pytest.param(
            ENTRY_AFTER_A_CLOSE_MOVED_AHEAD_OF_AN_ENTRY_RESENT,
            id="an entry after a close, beside an entry sent again",
        ),
    ],
)
def test_a_cycle_booking_an_exit_is_not_excused(scenario):
    assert not booking_sent_beside_an_earlier_booking_it_leaves_out(scenario)


@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(
            Scenario(held={A: 1, B: 1}, bookings=(exits(A, 1), exits(B, 1, after=()))),
            id="the booking left out sent at once",
        ),
        pytest.param(
            Scenario(
                held={A: 1, B: 1},
                bookings=(exits(A, 1, label=A_EXIT), exits(B, 1, after=(A_EXIT,))),
            ),
            id="every booking ahead named",
        ),
    ],
)
def test_a_booking_leaving_out_none_sent_later_than_at_once(scenario):
    assert not booking_sent_beside_an_earlier_booking_it_leaves_out(scenario)


async def test_a_parity_failure_s_class_passing():
    await unless_a_known_failure(
        _passes,
        ENTRIES_ONE_BOOKED_BESIDE_A_WAITING_ENTRY,
        excusing=known_parity_failures,
    )


async def test_a_failure_no_predicate_matches():
    with pytest.raises(AssertionError, match="an invariant broke"):
        await unless_a_known_failure(
            _fails, TWO_EXITS_EACH_WITHIN_THE_VENUE, excusing=known_parity_failures
        )


async def _passes() -> None:
    return None


async def _fails() -> None:
    raise AssertionError("an invariant broke")


def _books_every_profile(scenario: Scenario) -> bool:
    return _booking_tags(scenario) == set(PROFILE_TAGS)


def _booking_tags(scenario: Scenario) -> set[str]:
    return {member.tag for member in scenario.members()}


def _tags(members: list[Booking | Cancel], *, is_exit: bool) -> set[str]:
    return {member.tag for member in members if member.is_exit is is_exit}


def _labels_booked_before_their_waiters(scenario: Scenario) -> bool:
    booked_labels: set[str] = set()
    for booked in scenario.bookings:
        waited = () if isinstance(booked, Cancel) else booked.after or ()
        if not set(waited) <= booked_labels:
            return False
        if booked.label is not None:
            booked_labels.add(booked.label)
    return True
