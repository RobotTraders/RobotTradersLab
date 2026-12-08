import asyncio
import logging
from dataclasses import replace
from unittest.mock import Mock

import pytest

from robottraderslab import Symbol
from robottraderslab.exchanges import PositionSnapshot
from robottraderslab.futures import FuturesAccount
from robottraderslab.planner.lane import LaneAction, call_from, next_step
from robottraderslab.planner.lane_order import LaneKind, LaneOrder, Step
from robottraderslab.planner.ledger import Ledger
from robottraderslab.strategies import StrategyRequirements
from robottraderslab_core.engine import to_quantity, to_step_count
from robottraderslab_core.exceptions import (
    ExchangeRecoverableError,
    ExchangeTransientError,
    InsufficientMarginError,
)
from robottraderslab_core.exchanges import OrderSide, PlacedOrder, VenueFill

BTC = Symbol.create("BTC/USDT:USDT")
ETH = Symbol.create("ETH/USDT:USDT")
NO_RETRY = (1, 0.0)
ONE_RETRY = (2, 0.0)
HALF = 0.5
TAKE_PROFIT_PRICE = 110.0
LANE_BOUND_SECONDS = 5.0
DENIAL = "below the minimum order value"
CAPPED = True
PLAIN = False


async def test_orders_left_waiting_on_each_other_are_reported_one_warning_each(
    account, requirements, caplog
):
    first = LaneOrder(account.long_entry(BTC, 1.0).build(), 0, LaneKind.ENTRY)
    second = LaneOrder(account.short_entry(BTC, 1.0).build(), 1, LaneKind.ENTRY)
    first.waits_on.append(second)
    second.waits_on.append(first)
    lane = _lane(account, [first, second], Ledger(0))

    with caplog.at_level(logging.WARNING):
        await lane.execute()

    assert [record.levelname for record in caplog.records] == ["WARNING", "WARNING"]


class _NeverConfirmedLedger(Ledger):
    """A ledger no read settles, so the read before the plain part is asked for again and again."""

    def confirm(self, steps: int | None) -> None:
        return None


async def test_a_read_that_never_settles_the_count_ends_with_one_error(
    account, venue, requirements, caplog
):
    venue.get_open_positions.side_effect = _no_position_after_a_pause
    exit_order = account.long_exit(BTC, 1.0, reduce_only=False).build()
    lane = _lane(
        account,
        [LaneOrder(exit_order, 0, LaneKind.EXIT, residual=to_step_count(1.0))],
        _NeverConfirmedLedger(0),
    )

    with caplog.at_level(logging.ERROR):
        await asyncio.wait_for(lane.execute(), timeout=LANE_BOUND_SECONDS)

    assert [record.levelname for record in caplog.records] == ["ERROR"]
    assert (
        caplog.records[0]
        .getMessage()
        .endswith(
            "made no progress, so the orders left are not sent: exit of no profile on "
            "BTC/USDT:USDT (1.0 left)"
        )
    )


async def test_a_step_making_no_progress_after_a_cut_is_taken_once(
    account, venue, requirements
):
    venue.get_open_positions.side_effect = _no_position_after_a_pause
    cut = LaneOrder(
        account.long_exit(BTC, 1.0).build(),
        0,
        LaneKind.EXIT,
        capped=True,
        residual=to_step_count(1.0),
    )
    plain = LaneOrder(
        account.long_exit(BTC, 1.0, reduce_only=False).build(),
        1,
        LaneKind.EXIT,
        residual=to_step_count(1.0),
        waits_on=[cut],
    )
    lane = _lane(account, [cut, plain], _NeverConfirmedLedger(0))

    await asyncio.wait_for(lane.execute(), timeout=LANE_BOUND_SECONDS)

    assert venue.get_open_positions.await_count == 1


async def test_an_error_after_an_accepted_order_keeps_its_outcome(
    account, venue, requirements, caplog
):
    venue.place_market_order.side_effect = [
        PlacedOrder(order_id="accepted"),
        ValueError("an answer the connector could not parse"),
    ]
    entries = [
        LaneOrder(account.long_entry(BTC, 1.0).build(), 0, LaneKind.ENTRY),
        LaneOrder(account.long_entry(BTC, 2.0).build(), 1, LaneKind.ENTRY),
    ]
    lane = _lane(account, entries, Ledger(0))

    with caplog.at_level(logging.ERROR):
        sent = await lane.execute()

    assert [outcome.placed_order.order_id for outcome in sent.orders] == ["accepted"]
    assert [record.levelname for record in caplog.records] == ["ERROR"]


@pytest.fixture
def counting_fails(
    account: FuturesAccount, venue: Mock, requirements: StrategyRequirements
) -> tuple[LaneAction, Ledger]:
    """A lane whose entry the venue accepts and whose fill then cannot be read, an exit waiting on it."""
    venue.place_market_order.return_value = PlacedOrder(
        order_id="accepted", get_fill=_unparsable_fill
    )
    entry = LaneOrder(
        account.long_entry(BTC, 1.0).tag("1d-a").build(), 0, LaneKind.ENTRY
    )
    exit_order = LaneOrder(
        account.short_exit(BTC, 1.0, reduce_only=False).tag("1d-b").build(),
        1,
        LaneKind.EXIT,
        residual=to_step_count(1.0),
        waits_on=[entry],
    )
    ledger = Ledger(0)
    return _lane(account, [entry, exit_order], ledger), ledger


async def test_an_error_counting_an_accepted_order_keeps_its_outcome(
    counting_fails, caplog
):
    lane, _ = counting_fails

    with caplog.at_level(logging.ERROR):
        sent = await lane.execute()

    assert [outcome.placed_order.order_id for outcome in sent.orders] == ["accepted"]
    assert [record.levelname for record in caplog.records] == ["ERROR"]


async def test_an_error_counting_an_accepted_order_names_only_the_orders_left(
    counting_fails, caplog
):
    lane, _ = counting_fails

    with caplog.at_level(logging.ERROR):
        await lane.execute()

    assert (
        caplog.records[0]
        .getMessage()
        .endswith(
            "the orders left are not sent: exit of profile 1d-b on BTC/USDT:USDT (1.0 left); "
            "a fill the connector could not parse"
        )
    )


async def test_an_internal_error_names_what_is_left_of_a_partly_sent_exit(
    account, venue, requirements, caplog
):
    venue.place_market_order.return_value = PlacedOrder(order_id="piece")
    venue.get_open_positions.side_effect = ValueError("an unparsable position")
    exit_order = LaneOrder(
        account.long_exit(BTC, 2.0, reduce_only=False).tag("1d-a").build(),
        0,
        LaneKind.EXIT,
        residual=to_step_count(2.0),
    )
    lane = _lane(account, [exit_order], Ledger(to_step_count(1.0)))

    with caplog.at_level(logging.ERROR):
        await lane.execute()

    assert (
        caplog.records[-1]
        .getMessage()
        .endswith(
            "the orders left are not sent: exit of profile 1d-a on BTC/USDT:USDT "
            "(1.0 left); an unparsable position"
        )
    )


async def test_an_internal_error_counts_an_accepted_plain_part_as_sent(
    account, venue, requirements, caplog
):
    venue.place_market_order.return_value = PlacedOrder(
        order_id="piece", get_fill=_unparsable_fill
    )
    venue.get_open_positions.return_value = {}
    first = LaneOrder(
        account.long_exit(BTC, 2.0, reduce_only=False).tag("1d-a").build(),
        0,
        LaneKind.EXIT,
        residual=to_step_count(2.0),
    )
    second = LaneOrder(
        account.long_exit(BTC, 1.0, reduce_only=False).tag("1d-b").build(),
        1,
        LaneKind.EXIT,
        residual=to_step_count(1.0),
        waits_on=[first],
    )
    lane = _lane(account, [first, second], Ledger(0))

    with caplog.at_level(logging.ERROR):
        await lane.execute()

    assert (
        caplog.records[-1]
        .getMessage()
        .endswith(
            "the orders left are not sent: exit of profile 1d-b on BTC/USDT:USDT "
            "(1.0 left); a fill the connector could not parse"
        )
    )


async def test_an_internal_error_counting_a_batch_names_what_is_left_of_its_exit(
    account, venue, requirements, caplog
):
    venue.place_orders.return_value = [
        PlacedOrder(order_id="piece"),
        PlacedOrder(order_id="entry", get_fill=_unparsable_fill),
    ]
    batch = account.place_orders(
        [
            account.long_exit(BTC, 2.0, reduce_only=False).tag("1d-a"),
            account.long_entry(BTC, 1.0).tag("1d-b"),
        ]
    )
    exit_order, entry = batch.orders
    lane = _lane(
        account,
        [
            LaneOrder(
                exit_order, 0, LaneKind.EXIT, residual=to_step_count(2.0), batch=batch
            ),
            LaneOrder(entry, 0, LaneKind.ENTRY, batch=batch),
        ],
        Ledger(to_step_count(1.0)),
    )

    with caplog.at_level(logging.ERROR):
        await lane.execute()

    assert (
        caplog.records[-1]
        .getMessage()
        .endswith(
            "the orders left are not sent: exit of profile 1d-a on BTC/USDT:USDT "
            "(1.0 left); a fill the connector could not parse"
        )
    )


@pytest.mark.parametrize(
    ("answer", "words"),
    [
        pytest.param(
            ExchangeTransientError("timed out"),
            "since the answer to its reduce-only part is unknown",
            id="an unknown answer",
        ),
        pytest.param(
            ExchangeRecoverableError("refused"),
            "since the venue did not accept its reduce-only part",
            id="a refusal",
        ),
    ],
)
async def test_the_warning_of_a_batched_exit_whose_piece_did_not_go_through(
    account, venue, requirements, answer, words, caplog
):
    venue.place_orders.side_effect = answer
    batch = account.place_orders([account.long_exit(BTC, 2.0)])
    lane = _lane(
        account,
        [
            LaneOrder(
                batch.orders[0],
                0,
                LaneKind.EXIT,
                capped=True,
                residual=to_step_count(2.0),
                batch=batch,
            )
        ],
        Ledger(to_step_count(1.0)),
    )

    with caplog.at_level(logging.WARNING):
        await lane.execute()

    assert words in caplog.text


async def test_the_warning_of_a_denied_exit_sent_alone(
    account, venue, requirements, caplog
):
    denied = replace(account.long_exit(BTC, 2.0).build(), denial=DENIAL)
    lane = _lane(
        account,
        [LaneOrder(denied, 0, LaneKind.EXIT, capped=True, residual=to_step_count(2.0))],
        Ledger(to_step_count(1.0)),
    )

    with caplog.at_level(logging.WARNING):
        await lane.execute()

    assert "since the venue did not accept its reduce-only part" in caplog.text


async def test_the_warning_of_a_denied_exit_in_a_batch(
    account, venue, requirements, caplog
):
    batch = account.place_orders(
        [replace(account.long_exit(BTC, 2.0).build(), denial=DENIAL)]
    )
    lane = _lane(
        account,
        [
            LaneOrder(
                batch.orders[0],
                0,
                LaneKind.EXIT,
                capped=True,
                residual=to_step_count(2.0),
                batch=batch,
            )
        ],
        Ledger(to_step_count(1.0)),
    )

    with caplog.at_level(logging.WARNING):
        await lane.execute()

    assert "since the venue did not accept its reduce-only part" in caplog.text


async def test_an_internal_error_leaves_the_position_not_known_exactly(
    counting_fails,
):
    lane, ledger = counting_fails

    await lane.execute()

    assert not ledger.is_exact


@pytest.mark.parametrize(
    ("answer", "covered"),
    [
        pytest.param(
            ExchangeTransientError("timed out"),
            to_step_count(1.0),
            id="an unknown answer keeps it counted",
        ),
        pytest.param(ExchangeRecoverableError("refused"), 0, id="a refusal forgets it"),
    ],
)
async def test_a_resting_limit_stays_counted_unless_the_venue_refused_it(
    account, venue, requirements, answer, covered
):
    venue.place_limit_order.side_effect = answer
    take_profit = account.long_exit(BTC, 1.0).limit(TAKE_PROFIT_PRICE).build()
    ledger = Ledger(to_step_count(2.0))
    lane = _lane(account, [LaneOrder(take_profit, 0, LaneKind.RESTING)], ledger)

    await lane.execute()

    assert ledger.covered(OrderSide.SELL) == covered


async def test_a_close_hands_back_its_outcome(
    account, venue, requirements, make_long_position
):
    venue.get_open_positions.return_value = {BTC: make_long_position(BTC, 1.0)}
    venue.place_market_order.return_value = PlacedOrder(order_id="closed")
    close = LaneOrder(account.close_position(BTC).build(), 0, LaneKind.CLOSE)

    sent = await _lane(account, [close], Ledger(to_step_count(1.0))).execute()

    assert [outcome.placed_order.order_id for outcome in sent.orders] == ["closed"]


async def test_a_resting_exit_hands_back_its_outcome(account, venue, requirements):
    venue.place_limit_order.return_value = PlacedOrder(order_id="rested")
    take_profit = account.long_exit(BTC, 1.0).limit(TAKE_PROFIT_PRICE).build()
    resting = LaneOrder(take_profit, 0, LaneKind.RESTING)

    sent = await _lane(account, [resting], Ledger(to_step_count(2.0))).execute()

    assert [outcome.placed_order.order_id for outcome in sent.orders] == ["rested"]


@pytest.mark.parametrize(
    ("order_of", "kind", "level"),
    [
        pytest.param(
            lambda account: account.long_entry(BTC, 1.0).build(),
            LaneKind.ENTRY,
            logging.WARNING,
            id="an entry",
        ),
        pytest.param(
            lambda account: account.close_position(BTC).build(),
            LaneKind.CLOSE,
            logging.ERROR,
            id="a close",
        ),
    ],
)
async def test_an_order_given_up_on_after_its_attempts_is_reported_at_the_level_it_owes(
    account, venue, requirements, make_long_position, order_of, kind, level, caplog
):
    venue.get_open_positions.return_value = {BTC: make_long_position(BTC, 1.0)}
    venue.place_market_order.side_effect = ExchangeTransientError("timed out")
    lane = _lane(
        account, [LaneOrder(order_of(account), 0, kind)], Ledger(to_step_count(1.0))
    )

    with caplog.at_level(logging.WARNING):
        await lane.execute()

    (skip,) = (
        record for record in caplog.records if "skipped after" in record.getMessage()
    )
    assert skip.levelno == level


@pytest.mark.parametrize(
    ("order_of", "level"),
    [
        pytest.param(
            lambda account: account.long_entry(BTC, 1.0).limit(100.0).build(),
            logging.WARNING,
            id="a resting entry",
        ),
        pytest.param(
            lambda account: (
                account.long_exit(BTC, 1.0).limit(TAKE_PROFIT_PRICE).build()
            ),
            logging.ERROR,
            id="a resting take-profit",
        ),
    ],
)
async def test_a_resting_order_given_up_on_after_its_attempts_is_reported_at_the_level_it_owes(
    account, venue, requirements, order_of, level, caplog
):
    venue.place_limit_order.side_effect = ExchangeTransientError("timed out")
    lane = _lane(
        account,
        [LaneOrder(order_of(account), 0, LaneKind.RESTING)],
        Ledger(to_step_count(2.0)),
    )

    with caplog.at_level(logging.WARNING):
        await lane.execute()

    (skip,) = (
        record for record in caplog.records if "skipped after" in record.getMessage()
    )
    assert skip.levelno == level


async def test_a_reduce_only_order_not_booked_as_an_exit_given_up_on_names_its_profile(
    account, venue, requirements, caplog
):
    venue.place_limit_order.side_effect = ExchangeTransientError("timed out")
    reduce_only_order = replace(
        account.long_exit(BTC, 1.0).limit(TAKE_PROFIT_PRICE).tag("1d-a").build(),
        is_exit=False,
    )
    lane = _lane(
        account,
        [LaneOrder(reduce_only_order, 0, LaneKind.RESTING)],
        Ledger(to_step_count(2.0)),
    )

    with caplog.at_level(logging.WARNING):
        await lane.execute()

    (skip,) = (
        record for record in caplog.records if "skipped after" in record.getMessage()
    )
    assert skip.levelno == logging.ERROR
    assert "(profile 1d-a)" in skip.getMessage()


async def test_a_batch_of_entries_given_up_on_after_its_attempts_is_a_warning(
    account, venue, requirements, caplog
):
    venue.place_orders.side_effect = ExchangeTransientError("timed out")
    batch = account.place_orders(
        [
            account.long_entry(BTC, 1.0).tag("1d-a"),
            account.long_entry(BTC, 1.0).tag("1d-b"),
        ]
    )
    first, second = batch.orders
    lane = _lane(
        account,
        [
            LaneOrder(first, 0, LaneKind.ENTRY, batch=batch),
            LaneOrder(second, 1, LaneKind.ENTRY, batch=batch),
        ],
        Ledger(to_step_count(1.0)),
    )

    with caplog.at_level(logging.WARNING):
        await lane.execute()

    (skip,) = (
        record for record in caplog.records if "skipped after" in record.getMessage()
    )
    assert skip.levelno == logging.WARNING


async def test_a_batch_holding_an_exit_given_up_on_after_its_attempts_is_an_error(
    account, venue, requirements, caplog
):
    venue.place_orders.side_effect = ExchangeTransientError("timed out")
    batch = account.place_orders(
        [
            account.long_exit(BTC, 1.0, reduce_only=False).tag("1d-a"),
            account.long_entry(BTC, 1.0).tag("1d-b"),
        ]
    )
    exit_order, entry = batch.orders
    lane = _lane(
        account,
        [
            LaneOrder(
                exit_order, 0, LaneKind.EXIT, residual=to_step_count(1.0), batch=batch
            ),
            LaneOrder(entry, 1, LaneKind.ENTRY, batch=batch),
        ],
        Ledger(to_step_count(1.0)),
    )

    with caplog.at_level(logging.WARNING):
        await lane.execute()

    (skip,) = (
        record for record in caplog.records if "skipped after" in record.getMessage()
    )
    assert skip.levelno == logging.ERROR


async def test_a_close_that_times_out_leaves_no_exit_of_its_symbol_sent(
    account, venue, requirements, make_long_position
):
    venue.get_open_positions.return_value = {BTC: make_long_position(BTC, 1.0)}
    venue.place_market_order.side_effect = ExchangeTransientError("timed out")
    close = LaneOrder(account.close_position(BTC).build(), 0, LaneKind.CLOSE)
    exit_order = LaneOrder(
        account.long_exit(BTC, 2.0, reduce_only=False).build(),
        1,
        LaneKind.EXIT,
        residual=to_step_count(2.0),
        waits_on=[close],
    )
    lane = _lane(account, [close, exit_order], Ledger(to_step_count(1.0)))

    await lane.execute()

    assert venue.place_market_order.await_count == 1


async def test_a_close_refused_after_an_attempt_timed_out_leaves_no_exit_of_its_symbol_sent(
    account, venue, requirements, make_long_position
):
    venue.get_open_positions.return_value = {BTC: make_long_position(BTC, 1.0)}
    venue.place_market_order.side_effect = [
        ExchangeTransientError("timed out"),
        ExchangeRecoverableError("refused"),
    ]
    close = LaneOrder(account.close_position(BTC).build(), 0, LaneKind.CLOSE)
    exit_order = LaneOrder(
        account.long_exit(BTC, 2.0, reduce_only=False).build(),
        1,
        LaneKind.EXIT,
        residual=to_step_count(2.0),
        waits_on=[close],
    )
    lane = replace(
        _lane(account, [close, exit_order], Ledger(to_step_count(1.0))),
        retries=ONE_RETRY,
    )

    await lane.execute()

    assert venue.place_market_order.await_count == 2


async def test_a_close_finding_no_position_after_a_read_that_timed_out_leaves_the_exit_cut(
    account, venue, requirements
):
    venue.get_open_positions.side_effect = [ExchangeTransientError("timed out"), {}]
    close = LaneOrder(account.close_position(BTC).build(), 0, LaneKind.CLOSE)
    exit_order = LaneOrder(
        account.long_exit(BTC, 2.0, reduce_only=False).build(),
        1,
        LaneKind.EXIT,
        residual=to_step_count(2.0),
        waits_on=[close],
    )
    lane = replace(
        _lane(account, [close, exit_order], Ledger(to_step_count(1.0))),
        retries=ONE_RETRY,
    )

    await lane.execute()

    venue.place_market_order.assert_not_awaited()


async def test_a_close_of_a_share_unanswered_then_finding_no_position_leaves_the_exit_cut(
    account, venue, requirements, make_long_position
):
    venue.get_open_positions.side_effect = [{BTC: make_long_position(BTC, 2.0)}, {}]
    venue.place_market_order.side_effect = ExchangeTransientError("timed out")
    close = LaneOrder(account.close_position(BTC, HALF).build(), 0, LaneKind.CLOSE)
    exit_order = LaneOrder(
        account.long_exit(BTC, 2.0, reduce_only=False).build(),
        1,
        LaneKind.EXIT,
        residual=to_step_count(2.0),
        waits_on=[close],
    )
    lane = replace(
        _lane(account, [close, exit_order], Ledger(to_step_count(2.0))),
        retries=ONE_RETRY,
    )

    await lane.execute()

    assert venue.place_market_order.await_count == 1


async def test_a_close_whose_every_position_read_times_out_leaves_the_exit_cut(
    account, venue, requirements
):
    venue.get_open_positions.side_effect = ExchangeTransientError("timed out")
    close = LaneOrder(account.close_position(BTC).build(), 0, LaneKind.CLOSE)
    exit_order = LaneOrder(
        account.long_exit(BTC, 2.0, reduce_only=False).build(),
        1,
        LaneKind.EXIT,
        residual=to_step_count(2.0),
        waits_on=[close],
    )
    lane = _lane(account, [close, exit_order], Ledger(to_step_count(1.0)))

    await lane.execute()

    venue.place_market_order.assert_not_awaited()


async def test_the_retry_of_a_close_names_the_close(
    account, venue, requirements, make_long_position, caplog
):
    venue.get_open_positions.return_value = {BTC: make_long_position(BTC, 1.0)}
    venue.place_market_order.side_effect = [
        ExchangeTransientError("timed out"),
        PlacedOrder(order_id="closed"),
    ]
    close = LaneOrder(account.close_position(BTC).build(), 0, LaneKind.CLOSE)
    lane = replace(
        _lane(account, [close], Ledger(to_step_count(1.0))), retries=ONE_RETRY
    )

    with caplog.at_level(logging.DEBUG):
        await lane.execute()

    assert "ClosePositionAction.execute failed (attempt 1/2)" in caplog.text


async def test_a_reduce_only_piece_refused_for_margin_leaves_the_other_exits_sent(
    account, venue, requirements
):
    venue.place_market_order.side_effect = [
        InsufficientMarginError("no margin"),
        PlacedOrder(order_id="sent"),
    ]
    exits = [
        LaneOrder(
            account.long_exit(BTC, 1.0).tag(tag).build(),
            index,
            LaneKind.EXIT,
            capped=True,
            residual=to_step_count(1.0),
        )
        for index, tag in enumerate(("1d-a", "1d-c"))
    ]
    lane = _lane(account, exits, Ledger(to_step_count(2.0)))

    await lane.execute()

    assert venue.place_market_order.await_count == 2


@pytest.mark.parametrize(
    ("capped", "answer", "words"),
    [
        pytest.param(
            True,
            ExchangeTransientError("timed out"),
            "sends nothing more of 1.0, since the answer to its reduce-only part "
            "is unknown",
            id="a capped exit, an unknown answer",
        ),
        pytest.param(
            True,
            ExchangeRecoverableError("refused"),
            "sends nothing more of 1.0, since the venue did not accept its "
            "reduce-only part",
            id="a capped exit, a refusal",
        ),
        pytest.param(
            False,
            ExchangeTransientError("timed out"),
            "sends no plain remainder of 1.0, since the answer to its reduce-only "
            "part is unknown",
            id="an uncapped exit, an unknown answer",
        ),
        pytest.param(
            False,
            ExchangeRecoverableError("refused"),
            "sends no plain remainder of 1.0, since the venue did not accept its "
            "reduce-only part",
            id="an uncapped exit, a refusal",
        ),
    ],
)
async def test_the_warning_of_an_exit_whose_piece_did_not_go_through(
    account, venue, requirements, capped, answer, words, caplog
):
    venue.place_market_order.side_effect = answer
    exit_order = LaneOrder(
        account.long_exit(BTC, 2.0, reduce_only=capped).build(),
        0,
        LaneKind.EXIT,
        capped=capped,
        residual=to_step_count(2.0),
    )
    lane = _lane(account, [exit_order], Ledger(to_step_count(1.0)))

    with caplog.at_level(logging.WARNING):
        await lane.execute()

    assert words in caplog.text


@pytest.mark.parametrize(
    ("second", "eth_held", "chosen"),
    [
        pytest.param(
            (ETH, OrderSide.BUY, 1.0), -2.0, ETH, id="the side, buy before sell"
        ),
        pytest.param(
            (ETH, OrderSide.SELL, 0.5), 2.0, ETH, id="the size, the smaller first"
        ),
        pytest.param(
            (ETH, OrderSide.SELL, 1.0),
            2.0,
            BTC,
            id="the booking index, the earlier first",
        ),
    ],
)
def test_the_tie_between_one_profiles_exits(
    account, requirements, second, eth_held, chosen
):
    orders = [
        _exit(account, (BTC, OrderSide.SELL, 1.0), 0),
        _exit(account, second, 1),
    ]
    ledgers = {
        BTC: Ledger(to_step_count(2.0)),
        ETH: Ledger(to_step_count(eth_held)),
    }

    step = next_step(orders, ledgers, orders)

    assert step is not None
    assert step[0].symbol == chosen


@pytest.mark.parametrize(
    ("booked", "held", "sent"),
    [
        pytest.param(
            [
                (LaneKind.EXIT, OrderSide.SELL, 1.0, "1d-a", PLAIN),
                (LaneKind.EXIT, OrderSide.BUY, 1.0, "1d-b", CAPPED),
                (LaneKind.ENTRY, OrderSide.BUY, 2.0, "1d-c", PLAIN),
            ],
            0.0,
            ("1d-a", 1.0, PLAIN),
            id="a flat net, the entry larger than the room the plain exit spares",
        ),
        pytest.param(
            [
                (LaneKind.EXIT, OrderSide.BUY, 1.0, "1d-a", PLAIN),
                (LaneKind.EXIT, OrderSide.SELL, 1.0, "1d-b", CAPPED),
                (LaneKind.ENTRY, OrderSide.SELL, 2.0, "1d-c", PLAIN),
            ],
            0.0,
            ("1d-a", 1.0, PLAIN),
            id="the same mirrored",
        ),
        pytest.param(
            [
                (LaneKind.EXIT, OrderSide.BUY, 1.0, "1d-a", PLAIN),
                (LaneKind.EXIT, OrderSide.SELL, 3.0, "1d-b", PLAIN),
                (LaneKind.EXIT, OrderSide.BUY, 1.0, "1d-d", CAPPED),
            ],
            0.0,
            ("1d-a", 1.0, PLAIN),
            id="a plain exit within the room the other side's plain exits spare",
        ),
        pytest.param(
            [
                (LaneKind.EXIT, OrderSide.BUY, 3.0, "1d-a", PLAIN),
                (LaneKind.EXIT, OrderSide.SELL, 3.0, "1d-b", PLAIN),
                (LaneKind.EXIT, OrderSide.BUY, 1.0, "1d-d", CAPPED),
            ],
            0.0,
            ("1d-b", 3.0, PLAIN),
            id="a plain exit one step beyond the room the other side's plain exits spare",
        ),
        pytest.param(
            [
                (LaneKind.EXIT, OrderSide.BUY, 3.0, "1d-a", PLAIN),
                (LaneKind.ENTRY, OrderSide.SELL, 2.0, "1d-e", PLAIN),
                (LaneKind.EXIT, OrderSide.BUY, 1.0, "1d-d", CAPPED),
            ],
            3.0,
            ("1d-a", 3.0, PLAIN),
            id="a plain exit never displaced by an entry of the other side",
        ),
        pytest.param(
            [
                (LaneKind.EXIT, OrderSide.SELL, 3.0, "1d-a", PLAIN),
                (LaneKind.ENTRY, OrderSide.BUY, 2.0, "1d-c", PLAIN),
            ],
            0.0,
            ("1d-a", 3.0, PLAIN),
            id="an entry giving an uncapped exit part of its room after its plain part",
        ),
        pytest.param(
            [
                (LaneKind.EXIT, OrderSide.SELL, 3.0, "1d-a", CAPPED),
                (LaneKind.ENTRY, OrderSide.BUY, 2.0, "1d-c", PLAIN),
            ],
            0.0,
            ("1d-c", 2.0, PLAIN),
            id="an entry giving a capped exit part of its room first",
        ),
        pytest.param(
            [
                (LaneKind.EXIT, OrderSide.SELL, 1.0, "1d-a", PLAIN),
                (LaneKind.EXIT, OrderSide.SELL, 2.0, "1d-d", CAPPED),
                (LaneKind.EXIT, OrderSide.BUY, 1.0, "1d-b", CAPPED),
                (LaneKind.ENTRY, OrderSide.BUY, 2.0, "1d-c", PLAIN),
            ],
            0.0,
            ("1d-c", 2.0, PLAIN),
            id="the entry within the room a capped exit of the other side takes",
        ),
        pytest.param(
            [
                (LaneKind.EXIT, OrderSide.BUY, 1.0, "1d-a", PLAIN),
                (LaneKind.EXIT, OrderSide.SELL, 1.0, "1d-b", PLAIN),
                (LaneKind.EXIT, OrderSide.BUY, 1.0, "1d-d", CAPPED),
            ],
            0.0,
            ("1d-b", 1.0, PLAIN),
            id="a plain exit giving room before an earlier tag's plain exit taking it",
        ),
        pytest.param(
            [
                (LaneKind.EXIT, OrderSide.SELL, 1.0, "1d-a", PLAIN),
                (LaneKind.ENTRY, OrderSide.BUY, 2.0, "1d-c", PLAIN),
            ],
            0.0,
            ("1d-c", 2.0, PLAIN),
            id="no capped exit, the entry giving room first",
        ),
        pytest.param(
            [
                (LaneKind.EXIT, OrderSide.SELL, 1.0, "1d-a", PLAIN),
                (LaneKind.ENTRY, OrderSide.BUY, 2.0, "1d-c", PLAIN),
            ],
            -4.0,
            ("1d-a", 1.0, PLAIN),
            id="an entry short of giving room after the plain exit",
        ),
        pytest.param(
            [
                (LaneKind.EXIT, OrderSide.SELL, 1.0, "1d-a", PLAIN),
                (LaneKind.ENTRY, OrderSide.BUY, 4.0, "1d-c", PLAIN),
            ],
            -3.0,
            ("1d-c", 4.0, PLAIN),
            id="an entry crossing the net giving room first",
        ),
    ],
)
def test_the_order_sent_next_keeps_the_room_a_capped_exit_needs(
    account, requirements, booked, held, sent
):
    orders = _booked(account, booked)

    step = next_step(orders, {BTC: Ledger(to_step_count(held))}, orders)

    assert step is not None
    assert _sent(step) == sent


def test_the_room_an_entry_leaves_is_weighed_on_the_filled_bound_of_a_range(
    account, requirements
):
    plain, capped, entry, waiting = _booked(
        account,
        [
            (LaneKind.EXIT, OrderSide.BUY, 1.0, "1d-a", PLAIN),
            (LaneKind.EXIT, OrderSide.SELL, 2.0, "1d-b", CAPPED),
            (LaneKind.ENTRY, OrderSide.SELL, 2.0, "1d-c", PLAIN),
            (LaneKind.EXIT, OrderSide.BUY, 1.0, "1d-d", PLAIN),
        ],
    )
    capped.waits_on.append(plain)
    waiting.waits_on.append(entry)
    ledger = Ledger(0)
    ledger.widen(OrderSide.BUY, to_step_count(3.0))

    step = next_step(
        [plain, capped, entry, waiting], {BTC: ledger}, [plain, capped, entry, waiting]
    )

    assert step is not None
    assert _sent(step) == ("1d-c", 2.0, PLAIN)


def test_an_entry_a_capped_exit_waits_on_goes_before_the_plain_exit(
    account, requirements
):
    plain, capped, entry = _booked(
        account,
        [
            (LaneKind.EXIT, OrderSide.SELL, 1.0, "1d-a", PLAIN),
            (LaneKind.EXIT, OrderSide.BUY, 1.0, "1d-b", CAPPED),
            (LaneKind.ENTRY, OrderSide.BUY, 2.0, "1d-c", PLAIN),
        ],
    )
    capped.waits_on.append(entry)

    step = next_step([plain, capped, entry], {BTC: Ledger(0)}, [plain, capped, entry])

    assert step is not None
    assert _sent(step) == ("1d-c", 2.0, PLAIN)


def test_of_one_profiles_twin_plain_exits_the_one_no_order_waits_on_goes_first(
    account, requirements
):
    awaited, twin, entry = _booked(
        account,
        [
            (LaneKind.EXIT, OrderSide.SELL, 1.0, "1d-d", PLAIN),
            (LaneKind.EXIT, OrderSide.SELL, 1.0, "1d-d", PLAIN),
            (LaneKind.ENTRY, OrderSide.BUY, 1.0, "1d-a", PLAIN),
        ],
    )
    entry.waits_on.append(awaited)

    step = next_step([awaited, twin, entry], {BTC: Ledger(0)}, [awaited, twin, entry])

    assert step is not None
    assert step[0] is twin


def test_of_one_profiles_twin_exits_the_one_an_order_waits_on_takes_the_room_of_one(
    account, requirements
):
    twin, awaited, entry = _booked(
        account,
        [
            (LaneKind.EXIT, OrderSide.SELL, 1.0, "1d-d", CAPPED),
            (LaneKind.EXIT, OrderSide.SELL, 1.0, "1d-d", CAPPED),
            (LaneKind.ENTRY, OrderSide.BUY, 1.0, "1d-a", PLAIN),
        ],
    )
    entry.waits_on.append(awaited)

    step = next_step(
        [twin, awaited, entry],
        {BTC: Ledger(to_step_count(1.0))},
        [twin, awaited, entry],
    )

    assert step is not None
    assert step[0] is awaited


def test_a_batch_step_carries_a_reducing_peer_booked_as_no_exit_within_what_its_exits_leave(
    account, requirements
):
    batch = account.place_orders(
        [
            account.long_exit(BTC, 1.0).tag("1d-b"),
            account.long_exit(BTC, 2.0).tag("1d-c"),
            account.short_entry(BTC, 3.0).tag("1d-a"),
        ]
    )
    first_exit, second_exit, entry = batch.orders
    orders = [
        LaneOrder(
            first_exit,
            0,
            LaneKind.EXIT,
            capped=True,
            residual=to_step_count(1.0),
            batch=batch,
        ),
        LaneOrder(
            second_exit,
            1,
            LaneKind.EXIT,
            capped=True,
            residual=to_step_count(2.0),
            batch=batch,
        ),
        LaneOrder(
            replace(entry, reduce_only=True),
            2,
            LaneKind.EXIT,
            capped=True,
            residual=to_step_count(3.0),
            batch=batch,
        ),
    ]

    call = call_from(
        (orders[0], to_step_count(1.0), True),
        orders,
        {BTC: Ledger(to_step_count(4.0))},
        True,
    )

    assert [_sent(step) for step in call] == [
        ("1d-b", 1.0, True),
        ("1d-c", 2.0, True),
        ("1d-a", 1.0, True),
    ]


def test_a_batch_entry_that_is_no_market_order_is_refused(account, requirements):
    batch = account.place_orders(
        [
            account.long_exit(BTC, 1.0).tag("1d-b"),
            account.long_entry(BTC, 1.0).limit(90.0).tag("1d-c"),
        ]
    )
    exit_order, entry = batch.orders
    orders = [
        LaneOrder(
            exit_order,
            0,
            LaneKind.EXIT,
            capped=True,
            residual=to_step_count(1.0),
            batch=batch,
        ),
        LaneOrder(
            entry,
            1,
            LaneKind.ENTRY,
            batch=batch,
        ),
    ]

    with pytest.raises(TypeError):
        call_from(
            (orders[0], to_step_count(1.0), True),
            orders,
            {BTC: Ledger(to_step_count(2.0))},
            True,
        )


def _lane(
    account: FuturesAccount, orders: list[LaneOrder], ledger: Ledger
) -> LaneAction:
    return LaneAction(
        symbol=BTC,
        account=account,
        orders=orders,
        account_orders=orders,
        ledgers={BTC: ledger},
        open_orders_known=True,
        unanchored=frozenset(),
        retries=NO_RETRY,
    )


def _exit(
    account: FuturesAccount, booked: tuple[Symbol, OrderSide, float], index: int
) -> LaneOrder:
    """An exit of one profile, so that the tie key's side, size and booking index decide among two of them; `test_the_tie_between_one_profiles_exits_at_the_venue` holds the same three at the venue."""
    symbol, side, quantity = booked
    builder = (
        account.long_exit(symbol, quantity)
        if side is OrderSide.SELL
        else account.short_exit(symbol, quantity)
    )
    return LaneOrder(
        builder.tag("1d-a").build(),
        index,
        LaneKind.EXIT,
        capped=True,
        residual=to_step_count(quantity),
    )


def _booked(
    account: FuturesAccount,
    booked: list[tuple[LaneKind, OrderSide, float, str, bool]],
) -> list[LaneOrder]:
    return [_booked_order(account, *order, index) for index, order in enumerate(booked)]


def _sent(step: Step) -> tuple[str | None, float, bool]:
    order, steps, reduce_only = step
    return (order.booked.tag, to_quantity(steps), reduce_only)


def _booked_order(
    account: FuturesAccount,
    kind: LaneKind,
    side: OrderSide,
    quantity: float,
    tag: str,
    capped: bool,
    index: int,
) -> LaneOrder:
    if kind is LaneKind.ENTRY:
        entry = account.long_entry if side is OrderSide.BUY else account.short_entry
        return LaneOrder(entry(BTC, quantity).tag(tag).build(), index, kind)
    exit_order = account.short_exit if side is OrderSide.BUY else account.long_exit
    return LaneOrder(
        exit_order(BTC, quantity, reduce_only=capped).tag(tag).build(),
        index,
        kind,
        capped=capped,
        residual=to_step_count(quantity),
    )


async def _no_position_after_a_pause(
    *_: object, **__: object
) -> dict[Symbol, PositionSnapshot]:
    """A read that hands the event loop a turn, so that a bound on the lane can stop it."""
    await asyncio.sleep(0)
    return {}


async def _unparsable_fill() -> VenueFill | None:
    raise ValueError("a fill the connector could not parse")
