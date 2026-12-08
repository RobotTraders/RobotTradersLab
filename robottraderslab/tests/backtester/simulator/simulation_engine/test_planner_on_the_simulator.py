import logging
from datetime import datetime

import pytest
from simulation_fixture import SimulationFixture, enter_position

from robottraderslab import Symbol
from robottraderslab.backtester.simulator import FeeModel, fee_model_for
from robottraderslab.exchanges import OrderSide
from robottraderslab.futures import (
    BatchableOrderAction,
    FuturesAccount,
    FuturesOrderBuilder,
)
from robottraderslab.planner import plan_sends
from robottraderslab.strategies import (
    BookKeeper,
    PositionSide,
    PositionTracker,
    StrategyRequirements,
    TrackedPosition,
    TrackingId,
    profile_tag,
)
from robottraderslab_core.engine import (
    StepCount,
    execute_trading_actions,
    position_steps,
    to_quantity,
    to_step_count,
)
from robottraderslab_core.exchanges import BaseExchangeAction, PlacementReserve
from robottraderslab_core.strategies import AccountSnapshot, AccountSnapshots

_PRICE = 100.0
_TOO_LARGE_QUANTITY = 200.0
_SINCE = datetime.min

_HELD_STEPS = 3
_HELD_LONG_QUANTITY = 0.00003
_FLIPPING_QUANTITY = 0.00005
_FIRST_QUANTITY = 0.00001
_SECOND_QUANTITY = 0.00002
_OPPOSITE_QUANTITY = 0.00001
_ETH_PRICE = 2000.0
_ETH_RESTING_PRICE = 1000.0
_ETH_QUANTITY = 0.01
_TAKE_PROFIT_PRICE = 120.0
_STOP_PRICE = 80.0

FIRST = TrackingId("BTC/USDT:USDT@1h-a")
SECOND = TrackingId("BTC/USDT:USDT@1h-c")
OPPOSITE = TrackingId("BTC/USDT:USDT@1h-b")


@pytest.fixture
def position_tracker(
    strategy_requirements: StrategyRequirements,
    declared_account: FuturesAccount,
    btc_usdt_perp: Symbol,
) -> PositionTracker:
    return strategy_requirements.tracker.add(
        declared_account,
        symbols={FIRST: btc_usdt_perp, SECOND: btc_usdt_perp, OPPOSITE: btc_usdt_perp},
        tags={
            FIRST: profile_tag("1h", "a"),
            SECOND: profile_tag("1h", "c"),
            OPPOSITE: profile_tag("1h", "b"),
        },
    )


async def test_two_longs_exiting_against_a_short_send_a_plain_order_for_the_surplus(
    sim,
    declared_account,
    btc_usdt_perp,
    strategy_requirements,
    position_tracker,
    venue_arrivals,
):
    await _stack_two_longs_and_a_short(
        strategy_requirements, sim, declared_account, btc_usdt_perp
    )
    venue_arrivals.clear()
    exits = [
        declared_account.close_tracked_position(
            btc_usdt_perp, TrackedPosition(PositionSide.LONG, quantity)
        )
        .tag(tag)
        .build()
        for tag, quantity in (("1h-a", _FIRST_QUANTITY), ("1h-c", _SECOND_QUANTITY))
    ]

    await _send_and_fill(
        strategy_requirements, sim, declared_account, btc_usdt_perp, *exits
    )

    held = await sim.exchange.get_open_positions([btc_usdt_perp])
    strategy_requirements.tracker.refresh_all(
        await _account_snapshots(sim, declared_account, btc_usdt_perp)
    )
    assert venue_arrivals == [
        (OrderSide.SELL, to_step_count(_FIRST_QUANTITY), True),
        (OrderSide.SELL, to_step_count(_FIRST_QUANTITY), True),
        (OrderSide.SELL, to_step_count(_FIRST_QUANTITY), False),
    ]
    assert held[btc_usdt_perp].side == PositionSide.SHORT
    assert held[btc_usdt_perp].quantity == _OPPOSITE_QUANTITY
    assert position_tracker.get(OPPOSITE) == TrackedPosition(
        PositionSide.SHORT, _OPPOSITE_QUANTITY
    )
    assert position_tracker.get(FIRST) is None
    assert position_tracker.get(SECOND) is None


async def test_a_reduce_only_part_the_simulator_cuts_to_the_position_still_sends_its_remainder(
    sim, declared_account, btc_usdt_perp, strategy_requirements
):
    await _enter_tracked_long(
        strategy_requirements,
        sim,
        declared_account,
        btc_usdt_perp,
        to_quantity(_HELD_STEPS),
    )
    account_snapshots = await _account_snapshots(sim, declared_account, btc_usdt_perp)
    await sim.exchange.place_market_order(
        btc_usdt_perp, OrderSide.SELL, to_quantity(1), reduce_only=True
    )
    sim.simulate_on_current_ohlcvs(btc_usdt_perp, close=_PRICE)
    bookkeeper = BookKeeper()
    bookkeeper.add(
        declared_account.long_exit(
            btc_usdt_perp, to_quantity(_HELD_STEPS + 1), reduce_only=False
        ).tag("1h-a")
    )
    await plan_sends(strategy_requirements, account_snapshots, bookkeeper)

    await execute_trading_actions(bookkeeper.list_actions())
    sim.simulate_on_current_ohlcvs(btc_usdt_perp, close=_PRICE)

    assert _sold(sim) == [to_quantity(1), to_quantity(2), to_quantity(1)]
    assert await _held_steps(sim, btc_usdt_perp) == -1


@pytest.mark.parametrize(
    "order",
    [
        ("entry_b", "exit_a", "exit_c"),
        ("exit_a", "entry_b", "exit_c"),
        ("exit_a", "exit_c", "entry_b"),
    ],
)
async def test_two_longs_exiting_while_a_third_profile_enters_short(
    sim,
    declared_account,
    btc_usdt_perp,
    strategy_requirements,
    position_tracker,
    venue_arrivals,
    caplog,
    order,
):
    await _stack_two_longs(strategy_requirements, sim, declared_account, btc_usdt_perp)
    venue_arrivals.clear()
    booked = {
        "entry_b": declared_account.short_entry(btc_usdt_perp, _SECOND_QUANTITY)
        .tag("1h-b")
        .build(),
        "exit_a": declared_account.close_tracked_position(
            btc_usdt_perp, TrackedPosition(PositionSide.LONG, _FIRST_QUANTITY)
        )
        .tag("1h-a")
        .build(),
        "exit_c": declared_account.close_tracked_position(
            btc_usdt_perp, TrackedPosition(PositionSide.LONG, _SECOND_QUANTITY)
        )
        .tag("1h-c")
        .build(),
    }

    with caplog.at_level(logging.ERROR):
        await _send_and_fill(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            *[booked[name] for name in order],
        )

    held = await sim.exchange.get_open_positions([btc_usdt_perp])
    strategy_requirements.tracker.refresh_all(
        await _account_snapshots(sim, declared_account, btc_usdt_perp)
    )
    assert venue_arrivals == [
        (OrderSide.SELL, to_step_count(_FIRST_QUANTITY), True),
        (OrderSide.SELL, to_step_count(_SECOND_QUANTITY), True),
        (OrderSide.SELL, to_step_count(_SECOND_QUANTITY), False),
    ]
    assert _errors(caplog) == []
    assert held[btc_usdt_perp].side == PositionSide.SHORT
    assert held[btc_usdt_perp].quantity == _SECOND_QUANTITY
    assert position_tracker.get(OPPOSITE) == TrackedPosition(
        PositionSide.SHORT, _SECOND_QUANTITY
    )
    assert position_tracker.get(FIRST) is None
    assert position_tracker.get(SECOND) is None


class TestTwoLongsExitingBehindAThirdProfileShortEntry:
    async def test_an_exit_booked_after_a_cancel_booked_after_the_entry(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        caplog,
    ):
        await _stack_two_longs(
            strategy_requirements, sim, declared_account, btc_usdt_perp
        )
        bookkeeper = BookKeeper()
        bookkeeper.add(_short_entry(declared_account, btc_usdt_perp))
        cancel = bookkeeper.add(declared_account.cancel_orders(btc_usdt_perp), after=())
        first, second = _long_exits(declared_account, btc_usdt_perp)
        bookkeeper.add(first, after=cancel)
        bookkeeper.add(second)

        with caplog.at_level(logging.ERROR):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )

        assert _errors(caplog) == []
        assert await _tracked_steps(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            position_tracker,
        ) == await _held_steps(sim, btc_usdt_perp)
        assert position_tracker.get(FIRST) is None
        assert position_tracker.get(SECOND) is None

    async def test_an_exit_booked_behind_a_close_of_a_share(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        caplog,
    ):
        await _stack_two_longs(
            strategy_requirements, sim, declared_account, btc_usdt_perp
        )
        bookkeeper = BookKeeper()
        bookkeeper.add(_short_entry(declared_account, btc_usdt_perp))
        bookkeeper.add(declared_account.close_position(btc_usdt_perp, 0.5).tag("1h-c"))
        bookkeeper.add(_long_exits(declared_account, btc_usdt_perp)[0])

        with caplog.at_level(logging.ERROR):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )

        assert _errors(caplog) == []
        assert await _tracked_steps(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            position_tracker,
        ) == await _held_steps(sim, btc_usdt_perp)
        assert position_tracker.get(FIRST) is None

    async def test_the_entry_booked_after_a_cancel(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        caplog,
    ):
        await _stack_two_longs(
            strategy_requirements, sim, declared_account, btc_usdt_perp
        )
        bookkeeper = BookKeeper()
        cancel = bookkeeper.add(declared_account.cancel_orders(btc_usdt_perp), after=())
        bookkeeper.add(_short_entry(declared_account, btc_usdt_perp), after=cancel)
        for exit_order in _long_exits(declared_account, btc_usdt_perp):
            bookkeeper.add(exit_order)

        with caplog.at_level(logging.ERROR):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )

        assert _errors(caplog) == []
        assert await _tracked_steps(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            position_tracker,
        ) == await _held_steps(sim, btc_usdt_perp)
        assert position_tracker.get(FIRST) is None
        assert position_tracker.get(SECOND) is None

    async def test_the_exits_booked_behind_a_cancel_of_the_symbol(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        caplog,
    ):
        await _stack_two_longs(
            strategy_requirements, sim, declared_account, btc_usdt_perp
        )
        bookkeeper = BookKeeper()
        bookkeeper.add(_short_entry(declared_account, btc_usdt_perp))
        bookkeeper.add(declared_account.cancel_orders(btc_usdt_perp))
        for exit_order in _long_exits(declared_account, btc_usdt_perp):
            bookkeeper.add(exit_order)

        with caplog.at_level(logging.ERROR):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )

        assert _errors(caplog) == []
        assert await _tracked_steps(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            position_tracker,
        ) == await _held_steps(sim, btc_usdt_perp)
        assert position_tracker.get(FIRST) is None
        assert position_tracker.get(SECOND) is None

    async def test_the_exits_in_one_batch(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        caplog,
    ):
        await _stack_two_longs(
            strategy_requirements, sim, declared_account, btc_usdt_perp
        )
        bookkeeper = BookKeeper()
        bookkeeper.add(_short_entry(declared_account, btc_usdt_perp))
        bookkeeper.add(
            declared_account.place_orders(_long_exits(declared_account, btc_usdt_perp))
        )

        with caplog.at_level(logging.ERROR):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )

        assert _errors(caplog) == []
        assert await _tracked_steps(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            position_tracker,
        ) == await _held_steps(sim, btc_usdt_perp)
        assert position_tracker.get(FIRST) is None
        assert position_tracker.get(SECOND) is None


class TestACancelBookedBehindAnEntryAgainstTheNet:
    async def test_a_cancel_by_id_of_a_stop_loss_a_move_replaces(
        self, sim, declared_account, btc_usdt_perp, strategy_requirements
    ):
        await enter_position(
            sim, btc_usdt_perp, OrderSide.BUY, quantity=2.0, stop_loss=80.0
        )
        stop_loss = sim.open_orders[0]
        bookkeeper = BookKeeper()
        bookkeeper.add(declared_account.short_entry(btc_usdt_perp, 0.5).tag("1h-b"))
        bookkeeper.add(declared_account.move_stop_loss(btc_usdt_perp, 85.0))
        bookkeeper.add(declared_account.cancel_order(btc_usdt_perp, stop_loss.order_id))
        bookkeeper.add(_long_exit(declared_account, btc_usdt_perp, 1.0))

        await _plan_and_fill(
            strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
        )

        assert sim.open_orders == []

    async def test_a_cancel_by_id_of_an_order_a_modification_reshapes(
        self, sim, declared_account, btc_usdt_perp, strategy_requirements
    ):
        await enter_position(sim, btc_usdt_perp, OrderSide.BUY, quantity=2.0)
        resting = await sim.exchange.place_limit_order(
            symbol=btc_usdt_perp, side=OrderSide.BUY, quantity=0.5, price=90.0
        )
        bookkeeper = BookKeeper()
        bookkeeper.add(declared_account.short_entry(btc_usdt_perp, 0.5).tag("1h-b"))
        bookkeeper.add(
            declared_account.modify_order(
                resting.order_id,
                declared_account.long_entry(btc_usdt_perp, 0.5)
                .limit(price=85.0)
                .tag("1h-c"),
            )
        )
        bookkeeper.add(declared_account.cancel_order(btc_usdt_perp, resting.order_id))
        bookkeeper.add(_long_exit(declared_account, btc_usdt_perp, 1.0))

        await _plan_and_fill(
            strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
        )

        assert [order.limit_price for order in sim.open_orders] == [85.0]

    async def test_a_cancel_of_the_symbol_behind_a_modification_to_a_market_order(
        self, sim, declared_account, btc_usdt_perp, strategy_requirements, caplog
    ):
        await enter_position(sim, btc_usdt_perp, OrderSide.BUY, quantity=2.0)
        resting = await sim.exchange.place_limit_order(
            symbol=btc_usdt_perp, side=OrderSide.BUY, quantity=0.5, price=90.0
        )
        bookkeeper = BookKeeper()
        bookkeeper.add(declared_account.short_entry(btc_usdt_perp, 0.5).tag("1h-b"))
        bookkeeper.add(
            declared_account.modify_order(
                resting.order_id,
                declared_account.long_entry(btc_usdt_perp, 0.5).tag("1h-c"),
            )
        )
        bookkeeper.add(declared_account.cancel_orders(btc_usdt_perp))
        bookkeeper.add(_long_exit(declared_account, btc_usdt_perp, 1.0))

        with caplog.at_level(logging.WARNING):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )

        assert _errors(caplog) == []
        assert await _held_steps(sim, btc_usdt_perp) == to_step_count(1.0)

    async def test_a_cancel_of_the_symbol_behind_a_stop_loss_move(
        self, sim, declared_account, btc_usdt_perp, strategy_requirements
    ):
        await enter_position(
            sim, btc_usdt_perp, OrderSide.BUY, quantity=2.0, stop_loss=80.0
        )
        bookkeeper = BookKeeper()
        bookkeeper.add(declared_account.short_entry(btc_usdt_perp, 0.5).tag("1h-b"))
        bookkeeper.add(declared_account.move_stop_loss(btc_usdt_perp, 85.0))
        bookkeeper.add(declared_account.cancel_orders(btc_usdt_perp))
        bookkeeper.add(_long_exit(declared_account, btc_usdt_perp, 1.0))

        await _plan_and_fill(
            strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
        )

        assert sim.open_orders == []


class TestExitsStayingBehindAnOpposingEntry:
    @pytest.fixture
    def fee_model(self) -> FeeModel:
        return fee_model_for("exchange", PlacementReserve())

    @pytest.mark.parametrize(
        ("entry_steps", "booked_reduce_only", "sold_steps", "held_steps", "cut"),
        [
            pytest.param(2, False, 2 + 1 + 1, -1, False, id="the entry fills"),
            pytest.param(
                2, True, 2 + 1, 0, True, id="the entry fills, the exit is reduce-only"
            ),
            pytest.param(
                to_step_count(_TOO_LARGE_QUANTITY),
                False,
                2,
                _HELD_STEPS - 2,
                False,
                id="the venue refuses the entry",
            ),
            pytest.param(
                5, False, 5 + 2, _HELD_STEPS - 5 - 2, False, id="the entry flips"
            ),
            pytest.param(
                5,
                True,
                5,
                _HELD_STEPS - 5,
                True,
                id="the entry flips, the exit is reduce-only",
            ),
        ],
    )
    async def test_a_long_exiting_behind_a_short_entry_is_sized_from_the_answer_to_the_entry(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        caplog,
        entry_steps,
        booked_reduce_only,
        sold_steps,
        held_steps,
        cut,
    ):
        await _enter_tracked_long(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            to_quantity(_HELD_STEPS),
        )
        bookkeeper = BookKeeper()
        entry = bookkeeper.add(
            declared_account.short_entry(btc_usdt_perp, to_quantity(entry_steps)).tag(
                "1h-b"
            )
        )
        bookkeeper.add(
            _staying_exit(
                declared_account, btc_usdt_perp, reduce_only=booked_reduce_only
            ),
            after=entry,
        )

        with caplog.at_level(logging.WARNING):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )

        assert _errors(caplog) == []
        assert ("is cut by" in caplog.text) is cut
        assert sum(to_step_count(sold) for sold in _sold(sim)) == sold_steps
        assert await _held_steps(sim, btc_usdt_perp) == held_steps
        assert await _tracked_steps(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            position_tracker,
        ) == await _held_steps(sim, btc_usdt_perp)

    async def test_two_longs_exiting_behind_a_short_entry_that_fills_are_sized_from_the_position_it_leaves(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
    ):
        await _stack_two_longs(
            strategy_requirements, sim, declared_account, btc_usdt_perp
        )
        bookkeeper = BookKeeper()
        entry = bookkeeper.add(_short_entry(declared_account, btc_usdt_perp))
        for exit_order in _long_exits(declared_account, btc_usdt_perp):
            bookkeeper.add(exit_order, after=entry)

        await _plan_and_fill(
            strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
        )

        assert _sold(sim) == [_SECOND_QUANTITY, _FIRST_QUANTITY, _SECOND_QUANTITY]
        assert await _held_steps(sim, btc_usdt_perp) == -to_step_count(_SECOND_QUANTITY)
        assert await _tracked_steps(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            position_tracker,
        ) == await _held_steps(sim, btc_usdt_perp)

    async def test_a_long_exiting_behind_a_short_entry_the_simulator_cannot_fill_at_once(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        caplog,
    ):
        await _enter_tracked_long(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            to_quantity(_HELD_STEPS),
        )
        sim.simulation_engine.simulate_on_current_ohlcvs(datetime.now(), {})
        bookkeeper = BookKeeper()
        entry = bookkeeper.add(
            declared_account.short_entry(btc_usdt_perp, to_quantity(2)).tag("1h-b")
        )
        bookkeeper.add(
            _staying_exit(declared_account, btc_usdt_perp, reduce_only=False),
            after=entry,
        )

        with caplog.at_level(logging.WARNING):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )

        assert _errors(caplog) == []
        assert "is cut by" in caplog.text
        assert sum(to_step_count(sold) for sold in _sold(sim)) == 2 + 1
        assert await _held_steps(sim, btc_usdt_perp) == 0
        assert await _tracked_steps(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            position_tracker,
        ) == await _held_steps(sim, btc_usdt_perp)

    async def test_a_long_exiting_behind_a_short_entry_the_venue_refuses(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        caplog,
    ):
        await _send_and_fill(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            declared_account.long_entry(btc_usdt_perp, _HELD_LONG_QUANTITY)
            .tag("1h-a")
            .build(),
        )
        bookkeeper = BookKeeper()
        entry = bookkeeper.add(
            declared_account.short_entry(btc_usdt_perp, _TOO_LARGE_QUANTITY).tag("1h-b")
        )
        bookkeeper.add(
            declared_account.close_tracked_position(
                btc_usdt_perp, TrackedPosition(PositionSide.LONG, _HELD_LONG_QUANTITY)
            ).tag("1h-a"),
            after=entry,
        )

        with caplog.at_level(logging.ERROR):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )

        assert _errors(caplog) == []
        assert await _held_steps(sim, btc_usdt_perp) == 0
        assert await _tracked_steps(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            position_tracker,
        ) == await _held_steps(sim, btc_usdt_perp)
        assert position_tracker.get(OPPOSITE) is None
        assert position_tracker.get(FIRST) is None


class TestAMixedBatch:
    @pytest.fixture
    async def eth_listed(
        self,
        sim: SimulationFixture,
        declared_account: FuturesAccount,
        eth_usdt_perp: Symbol,
    ) -> Symbol:
        sim.simulation_engine.record_prices({eth_usdt_perp: _ETH_PRICE})
        await declared_account._read_instruments([eth_usdt_perp])
        return eth_usdt_perp

    async def test_two_exits_and_an_entry_against_the_position_listed_first(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        caplog,
    ):
        await _stack_two_longs(
            strategy_requirements, sim, declared_account, btc_usdt_perp
        )
        bookkeeper = BookKeeper()
        bookkeeper.add(
            declared_account.place_orders(
                [
                    _short_entry(declared_account, btc_usdt_perp),
                    *_long_exits(declared_account, btc_usdt_perp),
                ]
            )
        )

        with caplog.at_level(logging.ERROR):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )

        assert _errors(caplog) == []
        assert await _held_steps(sim, btc_usdt_perp) == -to_step_count(_SECOND_QUANTITY)
        assert await _tracked_steps(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            position_tracker,
        ) == await _held_steps(sim, btc_usdt_perp)
        assert position_tracker.get(FIRST) is None
        assert position_tracker.get(SECOND) is None

    async def test_an_exit_and_an_order_of_another_symbol_booked_after_an_entry_against_the_position(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        eth_listed,
        strategy_requirements,
        position_tracker,
        caplog,
    ):
        await _enter_tracked_long(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            to_quantity(_HELD_STEPS),
        )
        bookkeeper = BookKeeper()
        bookkeeper.add(_short_entry(declared_account, btc_usdt_perp))
        bookkeeper.add(
            declared_account.place_orders(
                [
                    _long_exit(
                        declared_account, btc_usdt_perp, to_quantity(_HELD_STEPS)
                    ),
                    _resting_entry(declared_account, eth_listed),
                ]
            )
        )

        with caplog.at_level(logging.ERROR):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )

        assert _errors(caplog) == []
        assert [order.symbol for order in sim.open_orders] == [eth_listed]
        assert await _held_steps(sim, btc_usdt_perp) == -to_step_count(_SECOND_QUANTITY)
        assert await _tracked_steps(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            position_tracker,
        ) == await _held_steps(sim, btc_usdt_perp)
        assert position_tracker.get(FIRST) is None

    async def test_an_exit_and_an_order_of_another_symbol_booked_after_the_entry_it_follows(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        eth_listed,
        strategy_requirements,
        position_tracker,
        caplog,
    ):
        await _enter_tracked_long(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            to_quantity(_HELD_STEPS),
        )
        bookkeeper = BookKeeper()
        entry = bookkeeper.add(
            declared_account.short_entry(btc_usdt_perp, to_quantity(2)).tag("1h-b")
        )
        bookkeeper.add(
            declared_account.place_orders(
                [
                    _staying_exit(declared_account, btc_usdt_perp, reduce_only=False),
                    _resting_entry(declared_account, eth_listed),
                ]
            ),
            after=entry,
        )

        with caplog.at_level(logging.WARNING):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )

        assert _errors(caplog) == []
        assert [order.symbol for order in sim.open_orders] == [eth_listed]
        assert sum(to_step_count(sold) for sold in _sold(sim)) == 2 + 1 + 1
        assert await _held_steps(sim, btc_usdt_perp) == -1
        assert await _tracked_steps(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            position_tracker,
        ) == await _held_steps(sim, btc_usdt_perp)

    async def test_an_exit_and_an_order_of_a_symbol_cancelled_between_the_entry_and_the_batch(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        eth_listed,
        strategy_requirements,
        position_tracker,
        caplog,
    ):
        await _enter_tracked_long(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            to_quantity(_HELD_STEPS),
        )
        bookkeeper = BookKeeper()
        bookkeeper.add(
            declared_account.short_entry(btc_usdt_perp, to_quantity(2)).tag("1h-b")
        )
        bookkeeper.add(declared_account.cancel_orders(eth_listed))
        bookkeeper.add(
            declared_account.place_orders(
                [
                    _staying_exit(declared_account, btc_usdt_perp, reduce_only=False),
                    _resting_entry(declared_account, eth_listed),
                ]
            )
        )

        with caplog.at_level(logging.WARNING):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )

        assert _errors(caplog) == []
        assert [order.symbol for order in sim.open_orders] == [eth_listed]
        assert await _tracked_steps(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            position_tracker,
        ) == await _held_steps(sim, btc_usdt_perp)

    @pytest.mark.parametrize("pinned", [False, True], ids=["booked after", "pinned"])
    async def test_an_exit_and_an_entry_against_the_position_booked_after_another_entry(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        caplog,
        pinned,
    ):
        await _enter_tracked_long(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            to_quantity(_HELD_STEPS),
        )
        bookkeeper = _exit_and_entry_behind_an_entry(
            declared_account, btc_usdt_perp, pinned=pinned
        )

        with caplog.at_level(logging.WARNING):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )

        assert _errors(caplog) == []
        assert sum(to_step_count(sold) for sold in _sold(sim)) == 2 + _HELD_STEPS + 1
        assert await _held_steps(sim, btc_usdt_perp) == -(2 + 1)
        assert position_tracker.get(FIRST) is None
        assert await _tracked_steps(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            position_tracker,
        ) == await _held_steps(sim, btc_usdt_perp)


class TestACloseOfAShareBookedAheadOfAnExit:
    async def test_the_exit_is_counted_against_what_the_close_leaves(
        self, sim, declared_account, btc_usdt_perp, strategy_requirements, caplog
    ):
        await enter_position(
            sim, btc_usdt_perp, OrderSide.BUY, quantity=to_quantity(_HELD_STEPS)
        )
        bookkeeper = BookKeeper()
        bookkeeper.add(declared_account.close_position(btc_usdt_perp, 0.5).tag("1h-c"))
        bookkeeper.add(
            declared_account.long_exit(
                btc_usdt_perp, to_quantity(_HELD_STEPS - 1), reduce_only=True
            ).tag("1h-a")
        )

        with caplog.at_level(logging.ERROR):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )

        assert _errors(caplog) == []
        assert await _held_steps(sim, btc_usdt_perp) == 0


class TestAShareOfAClose:
    @pytest.mark.parametrize(
        ("held", "closing_ratio", "filled"), [(0.1, 0.7, 0.07), (0.3, 2 / 3, 0.2)]
    )
    async def test_the_close_fills_its_exact_share(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        held,
        closing_ratio,
        filled,
    ):
        await _enter_tracked_long(
            strategy_requirements, sim, declared_account, btc_usdt_perp, held
        )

        await _send_and_fill(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            declared_account.close_position(btc_usdt_perp, closing_ratio)
            .tag("1h-a")
            .build(),
        )

        assert _sold(sim) == [filled]
        assert await _held_steps(sim, btc_usdt_perp) == to_step_count(
            held
        ) - to_step_count(filled)
        assert await _tracked_steps(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            position_tracker,
        ) == await _held_steps(sim, btc_usdt_perp)

    async def test_the_exit_booked_after_it_closes_what_the_close_left(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        caplog,
    ):
        await _enter_tracked_long(
            strategy_requirements, sim, declared_account, btc_usdt_perp, 0.3
        )
        bookkeeper = BookKeeper()
        bookkeeper.add(
            declared_account.close_position(btc_usdt_perp, 2 / 3).tag("1h-a")
        )
        bookkeeper.add(
            declared_account.close_tracked_position(
                btc_usdt_perp, TrackedPosition(PositionSide.LONG, 0.1)
            ).tag("1h-a")
        )

        with caplog.at_level(logging.ERROR):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )

        assert _errors(caplog) == []
        assert _sold(sim) == [0.2, 0.1]
        assert await _held_steps(sim, btc_usdt_perp) == 0
        assert (
            await _tracked_steps(
                strategy_requirements,
                sim,
                declared_account,
                btc_usdt_perp,
                position_tracker,
            )
            == 0
        )


class TestAnEntryTheSimulatorRefuses:
    @pytest.fixture
    def fee_model(self) -> FeeModel:
        return fee_model_for("exchange", PlacementReserve())

    async def test_the_exits_listed_after_it_in_one_batch_still_close_their_shares(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        caplog,
    ):
        await _stack_two_longs(
            strategy_requirements, sim, declared_account, btc_usdt_perp
        )
        bookkeeper = BookKeeper()
        bookkeeper.add(
            declared_account.place_orders(
                [
                    declared_account.short_entry(btc_usdt_perp, _TOO_LARGE_QUANTITY)
                    .tag("1h-b")
                    .build(),
                    *_long_exits(declared_account, btc_usdt_perp),
                ]
            )
        )

        with caplog.at_level(logging.WARNING):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )

        assert _errors(caplog) == []
        assert "Exchange rejected short market entry" in caplog.text
        assert await _held_steps(sim, btc_usdt_perp) == 0
        assert (
            await _tracked_steps(
                strategy_requirements,
                sim,
                declared_account,
                btc_usdt_perp,
                position_tracker,
            )
            == 0
        )
        assert position_tracker.get(OPPOSITE) is None

    async def test_the_exit_booked_after_it_still_closes_its_profile_share(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        caplog,
    ):
        await _send_and_fill(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            declared_account.long_entry(btc_usdt_perp, 3.0).tag("1h-a").build(),
        )
        await _send_and_fill(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            declared_account.short_entry(btc_usdt_perp, 2.0).tag("1h-b").build(),
        )

        with caplog.at_level(logging.ERROR):
            await _send_and_fill(
                strategy_requirements,
                sim,
                declared_account,
                btc_usdt_perp,
                declared_account.short_entry(btc_usdt_perp, _TOO_LARGE_QUANTITY)
                .tag("1h-c")
                .build(),
                declared_account.close_tracked_position(
                    btc_usdt_perp, TrackedPosition(PositionSide.SHORT, 2.0)
                )
                .tag("1h-b")
                .build(),
            )

        held = await sim.exchange.get_open_positions([btc_usdt_perp])
        strategy_requirements.tracker.refresh_all(
            await _account_snapshots(sim, declared_account, btc_usdt_perp)
        )
        assert _errors(caplog) == []
        assert held[btc_usdt_perp].side == PositionSide.LONG
        assert held[btc_usdt_perp].quantity == 3.0
        assert position_tracker.get(FIRST) == TrackedPosition(PositionSide.LONG, 3.0)
        assert position_tracker.get(OPPOSITE) is None
        assert position_tracker.get(SECOND) is None


class TestARestingExitBookedWithAnEntrySentAtOnce:
    @pytest.fixture(autouse=True)
    def _a_candle_has_closed(
        self, sim: SimulationFixture, btc_usdt_perp: Symbol
    ) -> None:
        sim.simulate_on_current_ohlcvs(btc_usdt_perp, close=_PRICE)

    @pytest.mark.parametrize(
        "reduce_only",
        [
            pytest.param(True, id="booked reduce-only"),
            pytest.param(False, id="booked plain"),
        ],
    )
    async def test_a_batch_from_flat_rests_its_take_profit_for_what_the_entry_filled(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        caplog,
        reduce_only,
    ):
        bookkeeper = BookKeeper()
        bookkeeper.add(
            declared_account.place_orders(
                [
                    _long_entry(declared_account, btc_usdt_perp, _FIRST_QUANTITY),
                    _take_profit(
                        declared_account, btc_usdt_perp, _FIRST_QUANTITY, reduce_only
                    ),
                ]
            )
        )

        with caplog.at_level(logging.ERROR):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )

        assert _errors(caplog) == []
        assert await _resting_orders(sim, btc_usdt_perp) == [(_FIRST_QUANTITY, True)]
        assert await _tracked_steps(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            position_tracker,
        ) == await _held_steps(sim, btc_usdt_perp)

    @pytest.mark.parametrize(
        "after",
        [
            pytest.param(None, id="the default waits"),
            pytest.param((), id="booked to wait on nothing"),
        ],
    )
    async def test_two_actions_from_flat_rest_the_take_profit_for_what_the_entry_filled(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        caplog,
        after,
    ):
        bookkeeper = BookKeeper()
        bookkeeper.add(_long_entry(declared_account, btc_usdt_perp, _FIRST_QUANTITY))
        bookkeeper.add(
            _take_profit(declared_account, btc_usdt_perp, _FIRST_QUANTITY, False),
            after=after,
        )

        with caplog.at_level(logging.ERROR):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )

        assert _errors(caplog) == []
        assert await _resting_orders(sim, btc_usdt_perp) == [(_FIRST_QUANTITY, True)]
        assert await _tracked_steps(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            position_tracker,
        ) == await _held_steps(sim, btc_usdt_perp)

    async def test_a_batch_from_flat_rests_its_stop_for_what_the_entry_filled(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        caplog,
    ):
        bookkeeper = BookKeeper()
        bookkeeper.add(
            declared_account.place_orders(
                [
                    _long_entry(declared_account, btc_usdt_perp, _FIRST_QUANTITY),
                    declared_account.long_exit(btc_usdt_perp, _FIRST_QUANTITY)
                    .trigger(_STOP_PRICE)
                    .tag("1h-a"),
                ]
            )
        )

        with caplog.at_level(logging.ERROR):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )

        assert _errors(caplog) == []
        assert await _resting_orders(sim, btc_usdt_perp) == [(_FIRST_QUANTITY, True)]
        assert await _tracked_steps(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            position_tracker,
        ) == await _held_steps(sim, btc_usdt_perp)

    async def test_an_exit_above_the_position_held_rests_for_what_the_entry_grew_it_to(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        caplog,
    ):
        await _enter_tracked_long(
            strategy_requirements, sim, declared_account, btc_usdt_perp, _FIRST_QUANTITY
        )
        bookkeeper = BookKeeper()
        bookkeeper.add(
            declared_account.long_entry(btc_usdt_perp, _SECOND_QUANTITY).tag("1h-c")
        )
        bookkeeper.add(
            _take_profit(declared_account, btc_usdt_perp, _HELD_LONG_QUANTITY, True)
        )

        with caplog.at_level(logging.ERROR):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )

        assert _errors(caplog) == []
        assert await _resting_orders(sim, btc_usdt_perp) == [
            (_HELD_LONG_QUANTITY, True)
        ]
        assert await _tracked_steps(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            position_tracker,
        ) == await _held_steps(sim, btc_usdt_perp)

    async def test_an_exit_behind_another_profiles_entry_against_the_position(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        caplog,
    ):
        await _enter_tracked_long(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            _HELD_LONG_QUANTITY,
        )
        bookkeeper = BookKeeper()
        bookkeeper.add(_short_entry(declared_account, btc_usdt_perp))
        bookkeeper.add(
            _take_profit(declared_account, btc_usdt_perp, _HELD_LONG_QUANTITY, True)
        )

        with caplog.at_level(logging.ERROR):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )

        assert _errors(caplog) == []
        assert await _resting_orders(sim, btc_usdt_perp) == [(_FIRST_QUANTITY, True)]
        assert await _tracked_steps(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            position_tracker,
        ) == await _held_steps(sim, btc_usdt_perp)


class TestTwoEntriesEachWithItsTakeProfit:
    @pytest.fixture(autouse=True)
    def _a_candle_has_closed(
        self, sim: SimulationFixture, btc_usdt_perp: Symbol
    ) -> None:
        sim.simulate_on_current_ohlcvs(btc_usdt_perp, close=_PRICE)

    async def test_two_profiles_each_booking_a_batch_from_flat(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        caplog,
    ):
        bookkeeper = BookKeeper()
        for tag in ("1h-a", "1h-c"):
            bookkeeper.add(
                declared_account.place_orders(
                    [
                        declared_account.long_entry(btc_usdt_perp, _FIRST_QUANTITY).tag(
                            tag
                        ),
                        declared_account.long_exit(btc_usdt_perp, _FIRST_QUANTITY)
                        .limit(price=_TAKE_PROFIT_PRICE)
                        .tag(tag),
                    ]
                )
            )

        with caplog.at_level(logging.WARNING):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )

        assert caplog.records == []
        assert await _resting_orders(sim, btc_usdt_perp) == [
            (_FIRST_QUANTITY, True),
            (_FIRST_QUANTITY, True),
        ]
        assert await _tracked_steps(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            position_tracker,
        ) == await _held_steps(sim, btc_usdt_perp)

    async def test_one_profile_booking_entry_take_profit_entry_take_profit(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        caplog,
    ):
        bookkeeper = BookKeeper()
        for _ in range(2):
            bookkeeper.add(
                _long_entry(declared_account, btc_usdt_perp, _FIRST_QUANTITY)
            )
            bookkeeper.add(
                _take_profit(declared_account, btc_usdt_perp, _FIRST_QUANTITY, True)
            )

        with caplog.at_level(logging.WARNING):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )

        assert caplog.records == []
        assert await _resting_orders(sim, btc_usdt_perp) == [
            (_FIRST_QUANTITY, True),
            (_FIRST_QUANTITY, True),
        ]
        assert await _tracked_steps(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            position_tracker,
        ) == await _held_steps(sim, btc_usdt_perp)


class TestARestingExitBesideAnEntryTheSimulatorRefuses:
    @pytest.fixture
    def fee_model(self) -> FeeModel:
        return fee_model_for("exchange", PlacementReserve())

    @pytest.fixture(autouse=True)
    def _a_candle_has_closed(
        self, sim: SimulationFixture, btc_usdt_perp: Symbol
    ) -> None:
        sim.simulate_on_current_ohlcvs(btc_usdt_perp, close=_PRICE)

    @pytest.mark.parametrize(
        ("reduce_only", "resting"),
        [
            pytest.param(True, [], id="booked reduce-only, nothing rests"),
            pytest.param(
                False, [(_FIRST_QUANTITY, False)], id="booked plain, it rests plain"
            ),
        ],
    )
    async def test_a_batch_from_flat(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        caplog,
        reduce_only,
        resting,
    ):
        bookkeeper = BookKeeper()
        bookkeeper.add(
            declared_account.place_orders(
                [
                    _long_entry(declared_account, btc_usdt_perp, _TOO_LARGE_QUANTITY),
                    _take_profit(
                        declared_account, btc_usdt_perp, _FIRST_QUANTITY, reduce_only
                    ),
                ]
            )
        )

        with caplog.at_level(logging.ERROR):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )

        assert _errors(caplog) == []
        assert await _resting_orders(sim, btc_usdt_perp) == resting
        assert await _held_steps(sim, btc_usdt_perp) == 0
        assert (
            await _tracked_steps(
                strategy_requirements,
                sim,
                declared_account,
                btc_usdt_perp,
                position_tracker,
            )
            == 0
        )


class TestARestingExitBesideEntriesOnBothSides:
    @pytest.fixture
    def fee_model(self) -> FeeModel:
        return fee_model_for("exchange", PlacementReserve())

    @pytest.fixture(autouse=True)
    def _a_candle_has_closed(
        self, sim: SimulationFixture, btc_usdt_perp: Symbol
    ) -> None:
        sim.simulate_on_current_ohlcvs(btc_usdt_perp, close=_PRICE)

    @pytest.mark.parametrize(
        ("long_quantity", "reduce_only", "resting"),
        [
            pytest.param(
                _TOO_LARGE_QUANTITY,
                True,
                [],
                id="the long refused, booked reduce-only, nothing rests",
            ),
            pytest.param(
                _TOO_LARGE_QUANTITY,
                False,
                [(_FIRST_QUANTITY, False)],
                id="the long refused, booked plain, it rests plain",
            ),
            pytest.param(
                _FIRST_QUANTITY,
                True,
                [(_FIRST_QUANTITY, True)],
                id="both fill, booked reduce-only, it rests reduce-only",
            ),
            pytest.param(
                _FIRST_QUANTITY,
                False,
                [(_FIRST_QUANTITY, True)],
                id="both fill, booked plain, it rests reduce-only",
            ),
        ],
    )
    async def test_a_take_profit_is_sized_from_what_the_entries_filled(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        caplog,
        long_quantity,
        reduce_only,
        resting,
    ):
        await _enter_tracked_long(
            strategy_requirements, sim, declared_account, btc_usdt_perp, _FIRST_QUANTITY
        )
        bookkeeper = BookKeeper()
        bookkeeper.add(
            declared_account.long_entry(btc_usdt_perp, long_quantity).tag("1h-c")
        )
        bookkeeper.add(
            declared_account.short_entry(btc_usdt_perp, _FIRST_QUANTITY).tag("1h-b")
        )
        bookkeeper.add(
            _take_profit(declared_account, btc_usdt_perp, _FIRST_QUANTITY, reduce_only)
        )

        with caplog.at_level(logging.ERROR):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )

        assert _errors(caplog) == []
        assert await _resting_orders(sim, btc_usdt_perp) == resting
        assert await _tracked_steps(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            position_tracker,
        ) == await _held_steps(sim, btc_usdt_perp)


async def _resting_orders(
    sim: SimulationFixture, btc_usdt_perp: Symbol
) -> list[tuple[float, bool]]:
    return [
        (order.quantity, order.reduce_only)
        for order in await sim.exchange.get_open_orders(
            [btc_usdt_perp], with_triggers=True
        )
    ]


def _long_entry(
    futures_account: FuturesAccount, btc_usdt_perp: Symbol, quantity: float
) -> FuturesOrderBuilder:
    return futures_account.long_entry(btc_usdt_perp, quantity).tag("1h-a")


def _take_profit(
    futures_account: FuturesAccount,
    btc_usdt_perp: Symbol,
    quantity: float,
    reduce_only: bool,
) -> FuturesOrderBuilder:
    return (
        futures_account.long_exit(btc_usdt_perp, quantity, reduce_only=reduce_only)
        .limit(price=_TAKE_PROFIT_PRICE)
        .tag("1h-a")
    )


async def _enter_tracked_long(
    strategy_requirements: StrategyRequirements,
    sim: SimulationFixture,
    futures_account: FuturesAccount,
    btc_usdt_perp: Symbol,
    quantity: float,
) -> None:
    await _send_and_fill(
        strategy_requirements,
        sim,
        futures_account,
        btc_usdt_perp,
        futures_account.long_entry(btc_usdt_perp, quantity).tag("1h-a").build(),
    )


async def _stack_two_longs(
    strategy_requirements: StrategyRequirements,
    sim: SimulationFixture,
    futures_account: FuturesAccount,
    btc_usdt_perp: Symbol,
) -> None:
    await _send_and_fill(
        strategy_requirements,
        sim,
        futures_account,
        btc_usdt_perp,
        futures_account.long_entry(btc_usdt_perp, _FIRST_QUANTITY).tag("1h-a").build(),
        futures_account.long_entry(btc_usdt_perp, _SECOND_QUANTITY).tag("1h-c").build(),
    )


async def _stack_two_longs_and_a_short(
    strategy_requirements: StrategyRequirements,
    sim: SimulationFixture,
    futures_account: FuturesAccount,
    btc_usdt_perp: Symbol,
) -> None:
    await _stack_two_longs(strategy_requirements, sim, futures_account, btc_usdt_perp)
    await _send_and_fill(
        strategy_requirements,
        sim,
        futures_account,
        btc_usdt_perp,
        futures_account.short_entry(btc_usdt_perp, _OPPOSITE_QUANTITY)
        .tag("1h-b")
        .build(),
    )


async def _send_and_fill(
    strategy_requirements: StrategyRequirements,
    sim: SimulationFixture,
    futures_account: FuturesAccount,
    btc_usdt_perp: Symbol,
    *actions: BaseExchangeAction,
) -> list[BaseExchangeAction]:
    bookkeeper = BookKeeper()
    for action in actions:
        bookkeeper.add(action)
    return await _plan_and_fill(
        strategy_requirements, sim, futures_account, btc_usdt_perp, bookkeeper
    )


async def _plan_and_fill(
    strategy_requirements: StrategyRequirements,
    sim: SimulationFixture,
    futures_account: FuturesAccount,
    btc_usdt_perp: Symbol,
    bookkeeper: BookKeeper,
) -> list[BaseExchangeAction]:
    await plan_sends(
        strategy_requirements,
        await _account_snapshots(sim, futures_account, btc_usdt_perp),
        bookkeeper,
    )
    sent = bookkeeper.list_actions()
    await execute_trading_actions(sent)
    sim.simulate_on_current_ohlcvs(btc_usdt_perp, close=_PRICE)
    return sent


async def _account_snapshots(
    sim: SimulationFixture, futures_account: FuturesAccount, btc_usdt_perp: Symbol
) -> AccountSnapshots:
    return AccountSnapshots(
        {
            futures_account.name: AccountSnapshot(
                account_name=futures_account.name,
                positions=await sim.exchange.get_open_positions([btc_usdt_perp]),
                executions=sim.simulation_engine.get_executions_since(_SINCE),
                executions_declared=True,
            )
        }
    )


def _sold(sim: SimulationFixture) -> list[float]:
    return [
        execution.quantity
        for execution in sim.simulation_engine.get_executions_since(_SINCE)
        if execution.side == OrderSide.SELL
    ]


def _errors(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.ERROR
    ]


def _short_entry(
    futures_account: FuturesAccount, btc_usdt_perp: Symbol
) -> BaseExchangeAction:
    return (
        futures_account.short_entry(btc_usdt_perp, _SECOND_QUANTITY).tag("1h-b").build()
    )


def _staying_exit(
    futures_account: FuturesAccount, btc_usdt_perp: Symbol, *, reduce_only: bool
) -> BatchableOrderAction:
    return (
        futures_account.long_exit(
            btc_usdt_perp, to_quantity(2), reduce_only=reduce_only
        )
        .tag("1h-a")
        .build()
    )


def _long_exits(
    futures_account: FuturesAccount, btc_usdt_perp: Symbol
) -> list[BatchableOrderAction]:
    return [
        futures_account.close_tracked_position(
            btc_usdt_perp, TrackedPosition(PositionSide.LONG, quantity)
        )
        .tag(tag)
        .build()
        for tag, quantity in (("1h-a", _FIRST_QUANTITY), ("1h-c", _SECOND_QUANTITY))
    ]


async def _tracked_steps(
    strategy_requirements: StrategyRequirements,
    sim: SimulationFixture,
    futures_account: FuturesAccount,
    btc_usdt_perp: Symbol,
    position_tracker: PositionTracker,
) -> StepCount:
    strategy_requirements.tracker.refresh_all(
        await _account_snapshots(sim, futures_account, btc_usdt_perp)
    )
    return sum(
        position_steps(position_tracker.get(tracking_id))
        for tracking_id in (FIRST, SECOND, OPPOSITE)
    )


async def _held_steps(sim: SimulationFixture, btc_usdt_perp: Symbol) -> StepCount:
    held = await sim.exchange.get_open_positions([btc_usdt_perp])
    return position_steps(held.get(btc_usdt_perp))


def _exit_and_entry_behind_an_entry(
    futures_account: FuturesAccount, btc_usdt_perp: Symbol, *, pinned: bool
) -> BookKeeper:
    bookkeeper = BookKeeper()
    entry = bookkeeper.add(
        futures_account.short_entry(btc_usdt_perp, to_quantity(2)).tag("1h-b")
    )
    batch = futures_account.place_orders(
        [
            _long_exit(futures_account, btc_usdt_perp, to_quantity(_HELD_STEPS)),
            futures_account.short_entry(btc_usdt_perp, to_quantity(1))
            .tag("1h-c")
            .build(),
        ]
    )
    if pinned:
        bookkeeper.add(batch, after=entry)
    else:
        bookkeeper.add(batch)
    return bookkeeper


def _resting_entry(
    futures_account: FuturesAccount, eth_usdt_perp: Symbol
) -> BatchableOrderAction:
    return (
        futures_account.long_entry(eth_usdt_perp, _ETH_QUANTITY)
        .limit(price=_ETH_RESTING_PRICE)
        .build()
    )


def _long_exit(
    futures_account: FuturesAccount, btc_usdt_perp: Symbol, quantity: float
) -> BatchableOrderAction:
    return (
        futures_account.close_tracked_position(
            btc_usdt_perp, TrackedPosition(PositionSide.LONG, quantity)
        )
        .tag("1h-a")
        .build()
    )
