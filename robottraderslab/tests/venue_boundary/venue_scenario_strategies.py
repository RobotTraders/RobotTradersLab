from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace

from hypothesis import event, reject
from hypothesis import strategies as st
from venue_double_helpers import BUY, SELL, Answer, FillsPart, VenueOptions
from venue_scenario_helpers import (
    PROFILE_TAGS,
    UNIT,
    Batch,
    Booking,
    Cancel,
    Scenario,
    closes,
    exits,
    market_entry,
)

MAX_SHARE = 3
MAX_ENTRY = 3
MAX_BOOKINGS = 5
MIN_BATCH = 2
MAX_BATCH = 3
HALVES_PER_UNIT = 2
DRAWN_ANSWERS = (
    Answer.FILLS,
    Answer.REFUSED,
    Answer.GIVES_UP,
    Answer.READS_NO_FILL,
)
POSITION_TAKEN_OFF_ONCE_IN_TEN = (False,) * 9 + (True,)
LEADS_THREE_TIMES_IN_FOUR = (True, True, True, False)
LEAD_AHEAD = "the exit waits on everything ahead"
LEAD_AFTER_NOTHING = "the entry waits on nothing"
LEAD_AFTER_ITS_LABEL = "the exit waits on the entry's label"
LEAD_SHAPES = (LEAD_AHEAD, LEAD_AFTER_NOTHING, LEAD_AFTER_ITS_LABEL)
type Waits = tuple[int, ...] | None


@st.composite
def scenarios(draw: st.DrawFn) -> Scenario:
    """A cycle of one to five profiles on BTC, each holding a share and booking exits or entries, on a venue drawn with it.

    Each profile holds a share of whole units from 3 short to 3 long, flat
    allowed, and books either exits or entries in the cycle, never both; a
    flat profile books entries. The cycle books one to five bookings, each a
    single order or a batch of two or three orders of different profiles: a
    market entry of 1 to 3 units on either side; an exit of the side the
    profile holds, booked reduce-only or not, of 1 unit up to what the
    profile's exits have not booked yet; or the close of the tracked share
    when the profile has booked no exit yet. Three cycles in four that have
    a profile booking entries and one booking exits lead with an entry of
    the first against the venue's net and an exit of the second, booked as
    T5 (the exit behind the entry), W1 (the entry after nothing) or W2 (the
    exit after the entry's label), the shapes the fixes of #1439, #1449 and
    #1450 were about. Each other booking waits on the actions ahead of it,
    on none, or on one earlier booking named by its label. Each profile
    booking entries gets one answer to its market orders, a whole fill more
    often than any other, and the venue has free margin or none and, in
    about one draw in twenty, the position taken off before the first order
    arrives.
    """
    profiles = draw(st.permutations(PROFILE_TAGS))[
        : draw(st.integers(1, len(PROFILE_TAGS)))
    ]
    shares = {tag: draw(st.integers(-MAX_SHARE, MAX_SHARE)) for tag in profiles}
    allowance = draw(_exit_allowance(shares))
    lead = _leading_entry(draw, shares, allowance)
    drawn = [*lead, *_drawn_bookings(draw, shares, allowance, len(lead))]
    bookings = _waiting(draw, drawn)
    scenario = Scenario(
        held={tag: units for tag, units in shares.items() if units != 0},
        bookings=_lead_waits(draw, bookings) if lead else bookings,
        venue=VenueOptions(
            answers=_answers(draw, drawn),
            no_free_margin=draw(st.booleans()),
            position_gone_before_first_order=draw(
                st.sampled_from(POSITION_TAKEN_OFF_ONCE_IN_TEN)
            ),
        ),
    )
    _mark_shapes(scenario)
    return scenario


@st.composite
def reorderings(draw: st.DrawFn, scenario: Scenario) -> Scenario:
    """The scenario under one listing of its bookings and of each batch's members, drawn among those that book each label before the bookings naming it."""
    bookings = scenario.bookings
    labelled = {
        booked.label: index
        for index, booked in enumerate(bookings)
        if booked.label is not None
    }
    order: list[int] = []
    while len(order) < len(bookings):
        ready = [
            index
            for index, booked in enumerate(bookings)
            if index not in order
            and all(labelled[label] in order for label in _waited_labels(booked))
        ]
        order.append(draw(st.sampled_from(ready)))
    return replace(
        scenario,
        bookings=tuple(_members_reordered(draw, bookings[index]) for index in order),
    )


async def unless_a_known_failure(
    check: Callable[[], Awaitable[None]],
    *matched_on: Scenario,
    excusing: Callable[[], tuple[Callable[[Scenario], bool], ...]],
) -> None:
    """Run `check`; when it fails and a predicate `excusing` lists matches one of `matched_on`, reject the example instead, counting the rejection as an event named after each predicate that matches.

    An example that passes is a passing example whatever predicate matches
    it, and a failure no predicate matches fails the test.

    Args:
        excusing: The predicates whose classes excuse what `check` asserts,
            `known_parity_failures` for parity.
    """
    try:
        await check()
    except AssertionError:
        matching = [
            known_failure.__name__
            for known_failure in excusing()
            if any(known_failure(scenario) for scenario in matched_on)
        ]
        if not matching:
            raise
        for name in matching:
            event(f"rejected by {name}")
        reject()


def known_parity_failures() -> tuple[Callable[[Scenario], bool], ...]:
    """The predicates of the classes whose pinned scenarios fail INV-7 alone: a generated example failing parity that one of them matches is rejected, and one failing any other invariant fails the test."""
    return (booking_sent_beside_an_earlier_booking_it_leaves_out,)


def booking_sent_beside_an_earlier_booking_it_leaves_out(scenario: Scenario) -> bool:
    """A booking whose `after` does not name a booking ahead of it that is sent later than at once, which the live cycle may then send ahead of that booking or between its orders and their resends, as the answers each waits on arrive, where the backtest sends the bookings one after the other in booking order.

    A booking left out is sent later than at once when it waits: booked
    after the first booking with no `after`, so that it follows every booking
    ahead of it, or with an `after` naming one; when it is a batch, whose
    members reach the venue one round trip apart; or when a member of it is
    answered `Answer.GIVES_UP`, so that it is sent again. A wait the booking
    only inherits through the booking it names does not hold either: the
    engine may move that booking ahead of the others, as it moves an exit
    ahead of an entry against the net, and the wait goes with the move.

    A scenario booking an exit is never excused: the engine then sends
    every market order of the cycle through one lane, in one order in both
    runners. It excuses INV-7 alone (`known_parity_failures`).
    """
    if any(member.is_exit for member in scenario.members()):
        return False
    labelled: dict[str, int] = {}
    for index, booked in enumerate(scenario.bookings):
        after = _after(booked)
        if after is not None:
            named = {labelled[label] for label in after}
            if any(
                _sent_later_than_at_once(scenario, earlier)
                for earlier in range(index)
                if earlier not in named
            ):
                return True
        if booked.label is not None:
            labelled[booked.label] = index
    return False


@st.composite
def _exit_allowance(draw: st.DrawFn, shares: Mapping[str, int]) -> dict[str, int]:
    entering = draw(st.sets(st.sampled_from(PROFILE_TAGS)))
    return {
        tag: abs(units)
        for tag, units in shares.items()
        if units != 0 and tag not in entering
    }


def _drawn_bookings(
    draw: st.DrawFn,
    shares: Mapping[str, int],
    allowance: dict[str, int],
    already: int,
) -> list[Booking | Batch]:
    drawn: list[Booking | Batch] = []
    for _ in range(draw(st.integers(0 if already else 1, MAX_BOOKINGS - already))):
        bookable = [tag for tag in shares if tag not in allowance or allowance[tag] > 0]
        if not bookable:
            break
        size = (
            draw(st.integers(MIN_BATCH, min(MAX_BATCH, len(bookable))))
            if len(bookable) >= MIN_BATCH and draw(st.booleans())
            else 1
        )
        tags = draw(st.permutations(bookable))[:size]
        members = [_member(draw, tag, shares[tag], allowance) for tag in tags]
        drawn.append(members[0] if size == 1 else Batch(orders=tuple(members)))
    return drawn


def _leading_entry(
    draw: st.DrawFn, shares: Mapping[str, int], allowance: dict[str, int]
) -> list[Booking | Batch]:
    entering = [tag for tag in shares if tag not in allowance]
    if (
        not entering
        or not allowance
        or not draw(st.sampled_from(LEADS_THREE_TIMES_IN_FOUR))
    ):
        return []
    net_units = sum(shares.values())
    side = (
        draw(st.sampled_from((BUY, SELL)))
        if net_units == 0
        else (SELL if net_units > 0 else BUY)
    )
    entry = market_entry(
        draw(st.sampled_from(entering)), side, draw(st.integers(1, MAX_ENTRY))
    )
    exiting = draw(st.sampled_from(sorted(allowance)))
    return [entry, _member(draw, exiting, shares[exiting], allowance)]


def _lead_waits(
    draw: st.DrawFn, bookings: Sequence[Booking | Batch]
) -> tuple[Booking | Batch, ...]:
    entry, exit_, *rest = bookings
    shape = draw(st.sampled_from(LEAD_SHAPES))
    event(f"leads with an entry against the net: {shape}")
    if shape == LEAD_AFTER_ITS_LABEL:
        entry = replace(entry, after=None, label=_label(0))
        exit_ = replace(exit_, after=(_label(0),))
    else:
        entry = replace(entry, after=() if shape == LEAD_AFTER_NOTHING else None)
        exit_ = replace(exit_, after=None)
    return (entry, exit_, *rest)


def _member(
    draw: st.DrawFn, tag: str, held_units: int, allowance: dict[str, int]
) -> Booking:
    if tag not in allowance:
        return market_entry(
            tag,
            draw(st.sampled_from((BUY, SELL))),
            draw(st.integers(1, MAX_ENTRY)),
        )
    if allowance[tag] == abs(held_units) and draw(st.booleans()):
        allowance[tag] = 0
        return closes(tag)
    units = draw(st.integers(1, allowance[tag]))
    allowance[tag] -= units
    return exits(tag, units, reduce_only=draw(st.booleans()))


def _waiting(
    draw: st.DrawFn, drawn: Sequence[Booking | Batch]
) -> tuple[Booking | Batch, ...]:
    waits = [draw(_waits(index)) for index in range(len(drawn))]
    named = {wait[0] for wait in waits if wait}
    return tuple(
        replace(
            booked,
            after=None if wait is None else tuple(_label(index) for index in wait),
            label=_label(index) if index in named else None,
        )
        for index, (booked, wait) in enumerate(zip(drawn, waits, strict=True))
    )


def _waits(index: int) -> st.SearchStrategy[Waits]:
    earlier = (
        [st.sampled_from(range(index)).map(lambda named: (named,))] if index else []
    )
    return st.one_of(st.none(), st.just(()), *earlier)


def _label(index: int) -> str:
    return f"booking {index + 1}"


def _answers(
    draw: st.DrawFn, drawn: Sequence[Booking | Batch]
) -> dict[str, Answer | FillsPart]:
    entries: dict[str, list[int]] = {}
    for booked in drawn:
        for member in booked.members():
            if not member.is_exit and member.units is not None:
                entries.setdefault(member.tag, []).append(member.units)
    return {tag: draw(_answer(min(units))) for tag, units in sorted(entries.items())}


def _answer(smallest_units: int) -> st.SearchStrategy[Answer | FillsPart]:
    fills_part = st.integers(1, smallest_units * HALVES_PER_UNIT - 1).map(
        lambda halves: FillsPart(halves * UNIT / HALVES_PER_UNIT)
    )
    return st.one_of(st.just(Answer.FILLS), st.sampled_from(DRAWN_ANSWERS), fills_part)


def _mark_shapes(scenario: Scenario) -> None:
    if any(isinstance(booked, Batch) for booked in scenario.bookings):
        event("a batch")
    if any(
        booked.after for booked in scenario.bookings if not isinstance(booked, Cancel)
    ):
        event("an after naming a booking")
    for answer in scenario.venue.answers.values():
        event(
            "an entry answered: fills part"
            if isinstance(answer, FillsPart)
            else f"an entry answered: {answer}"
        )
    if scenario.venue.no_free_margin:
        event("no free margin")
    if len({units > 0 for units in scenario.held.values()}) > 1:
        event("profiles on opposite sides")
    if scenario.venue.position_gone_before_first_order:
        event("the position taken off")


def _waited_labels(booked: Booking | Batch | Cancel) -> tuple[str, ...]:
    return _after(booked) or ()


def _members_reordered(
    draw: st.DrawFn, booked: Booking | Batch | Cancel
) -> Booking | Batch | Cancel:
    if not isinstance(booked, Batch):
        return booked
    return replace(booked, orders=tuple(draw(st.permutations(booked.orders))))


def _after(booked: Booking | Batch | Cancel) -> tuple[str, ...] | None:
    return None if isinstance(booked, Cancel) else booked.after


def _sent_later_than_at_once(scenario: Scenario, index: int) -> bool:
    booked = scenario.bookings[index]
    after = _after(booked)
    return (
        (after is None and index > 0)
        or bool(after)
        or len(booked.members()) > 1
        or any(
            scenario.venue.answers.get(member.tag) is Answer.GIVES_UP
            for member in booked.members()
        )
    )
