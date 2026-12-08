import pytest
from venue_double_helpers import BTC, BUY, ETH, SELL, CandleFill, OrderKind
from venue_invariant_helpers import assert_end_state
from venue_scenario_helpers import (
    PLAIN,
    REDUCE_ONLY,
    SHORT_TAKE_PROFIT_PRICE,
    STEPS_PER_UNIT,
    TAKE_PROFIT_PRICE,
    A,
    B,
    Batch,
    C,
    Cancel,
    EndState,
    RestingOrder,
    Scenario,
    booking_order,
    closes,
    closes_position,
    exits,
    market_entry,
    reorderings,
    replaces_resting_exit,
    resting_entry,
    resting_exit,
    run_in_backtest,
    run_in_live_cycles,
    waiting_on_nothing,
)

from robottraderslab.strategies import PositionSide

B_ENTRY = "b entry"
STOP_PRICE = 90.0
PRICE_BELOW_THE_EXIT = 105.0
NAMES_A_BOOKING_IS_WRITTEN_WITH = {
    "A": A,
    "B": B,
    "C": C,
    "BTC": BTC,
    "ETH": ETH,
    "SELL": SELL,
    "OrderKind": OrderKind,
    "PositionSide": PositionSide,
    "closes_position": closes_position,
    "exits": exits,
    "market_entry": market_entry,
    "replaces_resting_exit": replaces_resting_exit,
    "resting_entry": resting_entry,
    "resting_exit": resting_exit,
}
TWO_EXITS_IN_ONE_BATCH = Scenario(
    held={A: 1, C: 2},
    bookings=(Batch(orders=(exits(A, 1), exits(C, 2))),),
    end=EndState(shares={A: 0, C: 0}, venue=0),
)


async def test_each_member_of_a_batch_reaches_the_venue_under_its_own_tag():
    outcome = await run_in_backtest(TWO_EXITS_IN_ONE_BATCH)

    assert [(arrival.tag, arrival.call) for arrival in outcome.arrivals] == [
        (A, 1),
        (C, 1),
    ]


async def test_an_exit_after_a_named_entry_against_the_net_stays_behind_it():
    scenario = Scenario(
        held={A: 1},
        bookings=(
            market_entry(B, SELL, 1, label=B_ENTRY),
            exits(A, 1, after=(B_ENTRY,)),
        ),
        end=EndState(shares={A: 0, B: -1}, venue=-1),
    )

    outcome = await run_in_backtest(scenario)

    assert [arrival.tag for arrival in outcome.arrivals] == [B, A]


async def test_two_bookings_after_nothing_arrive_together():
    scenario = Scenario(
        held={},
        bookings=(
            waiting_on_nothing(market_entry(B, BUY, 1)),
            waiting_on_nothing(market_entry(C, BUY, 1)),
        ),
        end=EndState(shares={B: 1, C: 1}, venue=2),
    )

    outcome = await run_in_live_cycles(scenario)

    assert [(arrival.tag, arrival.held_steps) for arrival in outcome.arrivals] == [
        (B, 0),
        (C, 0),
    ]


def test_every_member_of_a_scenario_in_booking_order():
    entry = market_entry(B, SELL, 1)
    first_exit = exits(A, 1)
    second_exit = exits(C, 2)
    cancel = Cancel(tag=B)
    scenario = Scenario(
        held={A: 1, C: 2},
        bookings=(entry, Batch(orders=(first_exit, second_exit)), cancel),
        end=EndState(shares={A: 0, B: -1, C: 0}, venue=-1),
    )

    members = scenario.members()

    assert members == [entry, first_exit, second_exit, cancel]


def test_every_other_listing_of_the_bookings_and_of_a_batchs_members():
    scenario = Scenario(
        held={A: 1, C: 2},
        bookings=(
            market_entry(B, SELL, 1),
            Batch(orders=(exits(A, 1), exits(C, 2))),
        ),
        end=EndState(shares={A: 0, B: -1, C: 0}, venue=-1),
    )

    listings = [booking_order(listed) for listed in reorderings(scenario)]

    assert listings == [
        "1d-b entry, batch of 1d-c exit, 1d-a exit",
        "batch of 1d-a exit, 1d-c exit, 1d-b entry",
        "batch of 1d-c exit, 1d-a exit, 1d-b entry",
    ]


async def test_each_order_reaches_the_venue_named_for_its_booking():
    scenario = Scenario(
        held={A: 1, C: 2},
        bookings=(market_entry(B, SELL, 1), Batch(orders=(exits(A, 1), exits(C, 2)))),
        end=EndState(shares={A: 0, B: -1, C: 0}, venue=-1),
    )

    outcome = await run_in_backtest(scenario)

    assert sorted((arrival.booking, arrival.tag) for arrival in outcome.arrivals) == [
        ("#1 1d-b entry", B),
        ("#2 1d-a exit", A),
        ("#3 1d-c exit", C),
    ]


@pytest.mark.parametrize(
    "run",
    [
        pytest.param(run_in_backtest, id="backtest"),
        pytest.param(run_in_live_cycles, id="live cycles"),
    ],
)
async def test_a_resting_exit_filled_by_a_later_candle(run):
    scenario = Scenario(
        held={A: 2},
        bookings=(resting_exit(A, PositionSide.LONG, 1),),
        end=EndState(shares={A: 1}, venue=1),
        later_prices=(PRICE_BELOW_THE_EXIT, TAKE_PROFIT_PRICE),
    )

    outcome = await run(scenario)

    assert outcome.candle_fills == (
        CandleFill(
            symbol=BTC,
            side=SELL,
            steps=STEPS_PER_UNIT,
            tag=A,
            booking="#1 1d-a exit",
        ),
    )
    assert_end_state(scenario, outcome)


def test_a_booking_on_eth_is_described_with_its_symbol():
    booking = market_entry(B, SELL, 1, symbol=ETH)

    assert booking.described() == f"{B} entry on {ETH}"


def test_a_scenario_trades_eth_once_a_booking_names_it():
    scenario = Scenario(
        held={A: 1}, bookings=(exits(A, 1), market_entry(B, SELL, 1, symbol=ETH))
    )

    assert scenario.symbols() == (BTC, ETH)


async def test_a_symbol_restricted_to_exits_in_a_backtest():
    scenario = Scenario(held={A: 1}, bookings=(exits(A, 1),), restricted_to_exits=True)

    with pytest.raises(AssertionError, match="exit-only mode"):
        await run_in_backtest(scenario)


async def test_a_scenario_declaring_no_positions_books_each_share_as_it_holds_it():
    scenario = Scenario(
        held={A: 2},
        positions_declared=False,
        bookings=(closes(A),),
        end=EndState(shares={A: 0}, venue=0),
    )

    outcome = await run_in_backtest(scenario)

    assert outcome.sends() == {A: [(SELL, 2, REDUCE_ONLY, OrderKind.MARKET)]}


async def test_a_take_profit_of_a_short_rests_below_the_price():
    scenario = Scenario(
        held={A: -2},
        resting_exits={A: 1},
        bookings=(exits(A, 1, reduce_only=REDUCE_ONLY),),
        end=EndState(
            shares={A: -1},
            venue=-1,
            resting=(RestingOrder(A, BUY, 1, price=SHORT_TAKE_PROFIT_PRICE),),
        ),
    )

    outcome = await run_in_backtest(scenario)

    assert [(order.side, order.limit_price) for order in outcome.open_orders] == [
        (BUY, SHORT_TAKE_PROFIT_PRICE)
    ]


async def test_a_take_profit_rested_for_a_profile_holding_nothing():
    scenario = Scenario(held={A: 1}, resting_exits={B: 1}, bookings=(exits(A, 1),))

    with pytest.raises(AssertionError, match="holds nothing"):
        await run_in_backtest(scenario)


@pytest.mark.parametrize(
    "booking",
    [
        pytest.param(
            resting_exit(A, PositionSide.LONG, 1, kind=OrderKind.TRIGGER, price=95.0),
            id="a stop behind a trigger",
        ),
        pytest.param(
            resting_exit(A, PositionSide.LONG, 1, reduce_only=PLAIN),
            id="a take-profit booked plain",
        ),
        pytest.param(
            exits(A, 1, stop_loss=STOP_PRICE, notified=True, symbol=ETH),
            id="an exit on ETH carrying a stop-loss and a callback",
        ),
        pytest.param(market_entry(B, SELL, 1, symbol=ETH), id="an entry on ETH"),
        pytest.param(closes_position(C, 0.5), id="a close of half the position"),
        pytest.param(
            replaces_resting_exit(A, PositionSide.LONG, 3), id="a replacement"
        ),
        pytest.param(resting_entry(B, 1), id="a resting entry"),
    ],
)
def test_a_booking_prints_as_the_call_that_rebuilds_it(booking):
    rebuilt = eval(repr(booking), NAMES_A_BOOKING_IS_WRITTEN_WITH)

    assert rebuilt == booking
