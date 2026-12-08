import logging
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime
from typing import Any

import pytest
from simulation_fixture import SimulationFixture

from robottraderslab import Symbol
from robottraderslab.exchanges import OrderSide
from robottraderslab.futures import FuturesAccount
from robottraderslab.planner import plan_sends
from robottraderslab.strategies import (
    BookKeeper,
    PositionTracker,
    StrategyRequirements,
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
from robottraderslab_core.strategies import AccountSnapshot, AccountSnapshots

_PRICE = 100.0
_SINCE = datetime.min
_ENTRY_STEPS = 2
_LARGER_ENTRY_STEPS = 3
_TAKE_PROFIT_PRICE = 150.0

LONG_PROFILE = TrackingId("BTC/USDT:USDT@1h-a")
SHORT_PROFILE = TrackingId("BTC/USDT:USDT@1h-b")
THIRD_PROFILE = TrackingId("BTC/USDT:USDT@1h-c")
_PROFILES = {"1h-a": LONG_PROFILE, "1h-b": SHORT_PROFILE, "1h-c": THIRD_PROFILE}


def _plain_long_exit_then_short_exit(
    futures_account: FuturesAccount,
    symbol: Symbol,
    long_held: float,
    short_held: float,
) -> list[Any]:
    return [
        futures_account.long_exit(symbol, long_held, reduce_only=False).tag("1h-a"),
        futures_account.short_exit(symbol, short_held).tag("1h-b"),
    ]


def _plain_short_exit_then_long_exit(
    futures_account: FuturesAccount,
    symbol: Symbol,
    long_held: float,
    short_held: float,
) -> list[Any]:
    return [
        futures_account.short_exit(symbol, short_held, reduce_only=False).tag("1h-b"),
        futures_account.long_exit(symbol, long_held).tag("1h-a"),
    ]


def _both_exits_plain(
    futures_account: FuturesAccount,
    symbol: Symbol,
    long_held: float,
    short_held: float,
) -> list[Any]:
    return [
        futures_account.long_exit(symbol, long_held, reduce_only=False).tag("1h-a"),
        futures_account.short_exit(symbol, short_held, reduce_only=False).tag("1h-b"),
    ]


def _short_exit_then_plain_long_exit(
    futures_account: FuturesAccount,
    symbol: Symbol,
    long_held: float,
    short_held: float,
) -> list[Any]:
    return [
        futures_account.short_exit(symbol, short_held).tag("1h-b"),
        futures_account.long_exit(symbol, long_held, reduce_only=False).tag("1h-a"),
    ]


def _long_exit_then_plain_short_exit(
    futures_account: FuturesAccount,
    symbol: Symbol,
    long_held: float,
    short_held: float,
) -> list[Any]:
    return [
        futures_account.long_exit(symbol, long_held).tag("1h-a"),
        futures_account.short_exit(symbol, short_held, reduce_only=False).tag("1h-b"),
    ]


class TestTwoProfilesExitingOppositePositionsInOneBatch:
    @pytest.mark.parametrize(
        ("long_steps", "short_steps", "batched", "arrivals"),
        [
            pytest.param(
                1,
                1,
                _plain_long_exit_then_short_exit,
                [(OrderSide.SELL, 1, False), (OrderSide.BUY, 1, True)],
                id="the plain long exit listed first, the venue flat",
            ),
            pytest.param(
                1,
                1,
                _plain_short_exit_then_long_exit,
                [(OrderSide.BUY, 1, False), (OrderSide.SELL, 1, True)],
                id="the plain short exit listed first, the venue flat",
            ),
            pytest.param(
                1,
                1,
                _both_exits_plain,
                [(OrderSide.SELL, 1, False), (OrderSide.BUY, 1, True)],
                id="both exits plain, the venue flat",
            ),
            pytest.param(
                2,
                1,
                _plain_long_exit_then_short_exit,
                [
                    (OrderSide.SELL, 1, True),
                    (OrderSide.SELL, 1, False),
                    (OrderSide.BUY, 1, True),
                ],
                id="the plain long exit over the venue's long",
            ),
            pytest.param(
                1,
                1,
                _short_exit_then_plain_long_exit,
                [(OrderSide.SELL, 1, False), (OrderSide.BUY, 1, True)],
                id="the reduce-only short exit listed first, the venue flat",
            ),
            pytest.param(
                1,
                1,
                _long_exit_then_plain_short_exit,
                [(OrderSide.BUY, 1, False), (OrderSide.SELL, 1, True)],
                id="the reduce-only long exit listed first, the venue flat",
            ),
            pytest.param(
                2,
                1,
                _short_exit_then_plain_long_exit,
                [
                    (OrderSide.SELL, 1, True),
                    (OrderSide.SELL, 1, False),
                    (OrderSide.BUY, 1, True),
                ],
                id="the reduce-only short exit listed first, the venue long",
            ),
            pytest.param(
                1,
                2,
                _short_exit_then_plain_long_exit,
                [
                    (OrderSide.BUY, 1, True),
                    (OrderSide.SELL, 1, False),
                    (OrderSide.BUY, 1, True),
                ],
                id="the reduce-only short exit partly cut at its place, the venue short",
            ),
        ],
    )
    async def test_both_profiles_end_closed(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        venue_arrivals,
        caplog,
        long_steps,
        short_steps,
        batched,
        arrivals,
    ):
        long_held, short_held = to_quantity(long_steps), to_quantity(short_steps)
        await _hold_opposite_profiles(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            long_held,
            short_held,
        )
        venue_arrivals.clear()
        bookkeeper = _one_batch(
            declared_account,
            batched(declared_account, btc_usdt_perp, long_held, short_held),
        )

        with caplog.at_level(logging.INFO):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )
        await _refresh(strategy_requirements, sim, declared_account, btc_usdt_perp)

        assert venue_arrivals == arrivals
        assert _lines_at(caplog, logging.WARNING) == []
        assert await _held_steps(sim, btc_usdt_perp) == 0
        assert position_tracker.get(LONG_PROFILE) is None
        assert position_tracker.get(SHORT_PROFILE) is None

    @pytest.mark.parametrize(
        "exits",
        [
            pytest.param(
                _plain_long_exit_then_short_exit, id="the plain long exit listed first"
            ),
            pytest.param(
                _short_exit_then_plain_long_exit,
                id="the reduce-only short exit listed first",
            ),
        ],
    )
    async def test_an_entry_of_a_third_profile_on_the_side_of_the_later_exit(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        venue_arrivals,
        caplog,
        exits,
    ):
        await _hold_opposite_profiles(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            to_quantity(1),
            to_quantity(1),
        )
        venue_arrivals.clear()
        bookkeeper = _one_batch(
            declared_account,
            _entry_of_the_third_profile_after(declared_account, btc_usdt_perp, exits),
        )

        with caplog.at_level(logging.INFO):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )
        await _refresh(strategy_requirements, sim, declared_account, btc_usdt_perp)

        assert venue_arrivals == [
            (OrderSide.SELL, 1, False),
            (OrderSide.BUY, 1, True),
            (OrderSide.BUY, _ENTRY_STEPS, False),
        ]
        assert _lines_at(caplog, logging.WARNING) == []
        assert await _held_steps(sim, btc_usdt_perp) == _ENTRY_STEPS
        assert position_tracker.get(LONG_PROFILE) is None
        assert position_tracker.get(SHORT_PROFILE) is None
        assert position_steps(position_tracker.get(THIRD_PROFILE)) == _ENTRY_STEPS

    async def test_a_batch_whose_exits_count_on_no_plain_part_sends_its_plain_part_alone(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        venue_arrivals,
        batch_calls,
    ):
        await _hold_profiles(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            [
                declared_account.long_entry(btc_usdt_perp, to_quantity(1)).tag("1h-a"),
                declared_account.short_entry(btc_usdt_perp, to_quantity(1)).tag("1h-b"),
                declared_account.long_entry(btc_usdt_perp, to_quantity(1)).tag("1h-c"),
            ],
        )
        venue_arrivals.clear()
        batch_calls.clear()
        bookkeeper = _one_batch(
            declared_account,
            [
                declared_account.long_exit(btc_usdt_perp, to_quantity(1)).tag("1h-a"),
                declared_account.short_exit(
                    btc_usdt_perp, to_quantity(1), reduce_only=False
                ).tag("1h-b"),
            ],
        )

        await _plan_and_fill(
            strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
        )
        await _refresh(strategy_requirements, sim, declared_account, btc_usdt_perp)

        assert batch_calls == [1, 1]
        assert venue_arrivals == [(OrderSide.SELL, 1, True), (OrderSide.BUY, 1, False)]
        assert position_tracker.get(LONG_PROFILE) is None
        assert position_tracker.get(SHORT_PROFILE) is None


class TestExitsOfThreeProfilesInOneBatch:
    @pytest.mark.parametrize(
        ("held", "listed", "venue_after"),
        [
            pytest.param(
                [("1h-a", "short"), ("1h-b", "long"), ("1h-c", "long")],
                [
                    ("1h-c", "long", False),
                    ("1h-a", "short", True),
                    ("1h-b", "long", True),
                ],
                0,
                id="the plain long exit listed before two reduce-only exits",
            ),
            pytest.param(
                [("1h-a", "short"), ("1h-b", "long"), ("1h-c", "long")],
                [
                    ("1h-a", "short", True),
                    ("1h-b", "long", True),
                    ("1h-c", "long", False),
                ],
                0,
                id="the plain long exit listed after two reduce-only exits",
            ),
            pytest.param(
                [("1h-a", "short"), ("1h-b", "long"), ("1h-c", "long")],
                [
                    ("1h-c", "long", False),
                    ("1h-b", "long", True),
                    ("1h-a", "short", True),
                ],
                0,
                id="the plain long exit listed first, the long reduce-only exit next",
            ),
            pytest.param(
                [("1h-a", "short"), ("1h-b", "long"), ("1h-c", "long")],
                [
                    ("1h-a", "short", True),
                    ("1h-c", "long", False),
                    ("1h-b", "long", True),
                ],
                0,
                id="the plain long exit listed between the short and the long reduce-only exits",
            ),
            pytest.param(
                [("1h-a", "short"), ("1h-b", "long"), ("1h-c", "long")],
                [
                    ("1h-b", "long", True),
                    ("1h-a", "short", True),
                    ("1h-c", "long", False),
                ],
                0,
                id="the long reduce-only exit first, the plain long exit last",
            ),
            pytest.param(
                [("1h-a", "short"), ("1h-b", "long"), ("1h-c", "long")],
                [
                    ("1h-b", "long", True),
                    ("1h-c", "long", False),
                    ("1h-a", "short", True),
                ],
                0,
                id="the plain long exit listed between the long and the short reduce-only exits",
            ),
            pytest.param(
                [("1h-a", "short"), ("1h-b", "long"), ("1h-c", "long")],
                [("1h-c", "long", False), ("1h-b", "long", True)],
                -1,
                id="a plain long exit listed before a reduce-only one",
            ),
            pytest.param(
                [("1h-a", "short"), ("1h-b", "long"), ("1h-c", "long")],
                [("1h-b", "long", True), ("1h-c", "long", False)],
                -1,
                id="a plain long exit listed after a reduce-only one",
            ),
        ],
    )
    async def test_every_exiting_profile_ends_closed(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        caplog,
        held,
        listed,
        venue_after,
    ):
        await _hold_profiles(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            [_entry_of(declared_account, btc_usdt_perp, *holding) for holding in held],
        )
        bookkeeper = _one_batch(
            declared_account,
            [_exit_of(declared_account, btc_usdt_perp, *booked) for booked in listed],
        )

        with caplog.at_level(logging.INFO):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )
        await _refresh(strategy_requirements, sim, declared_account, btc_usdt_perp)

        assert _lines_at(caplog, logging.WARNING) == []
        assert await _held_steps(sim, btc_usdt_perp) == venue_after
        assert _still_held(position_tracker, listed) == []


class TestTwoOppositeExitsInABatchStayingBehindAnEntry:
    async def test_both_profiles_end_closed_once_the_entry_fills(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        venue_arrivals,
        caplog,
    ):
        await _hold_opposite_profiles(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            to_quantity(2),
            to_quantity(1),
        )
        venue_arrivals.clear()
        bookkeeper = BookKeeper()
        entry = bookkeeper.add(
            declared_account.short_entry(btc_usdt_perp, to_quantity(1)).tag("1h-c")
        )
        bookkeeper.add(
            declared_account.place_orders(
                _plain_long_exit_then_short_exit(
                    declared_account, btc_usdt_perp, to_quantity(2), to_quantity(1)
                )
            ),
            after=entry,
        )

        with caplog.at_level(logging.INFO):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )
        await _refresh(strategy_requirements, sim, declared_account, btc_usdt_perp)

        assert venue_arrivals == [
            (OrderSide.SELL, 1, False),
            (OrderSide.SELL, 2, False),
            (OrderSide.BUY, 1, True),
        ]
        assert _lines_at(caplog, logging.ERROR) == []
        assert await _held_steps(sim, btc_usdt_perp) == -1
        assert position_tracker.get(LONG_PROFILE) is None
        assert position_tracker.get(SHORT_PROFILE) is None

    async def test_an_entry_listed_after_the_exits_is_sent_after_them(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        venue_arrivals,
        caplog,
    ):
        await _hold_opposite_profiles(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            to_quantity(2),
            to_quantity(1),
        )
        venue_arrivals.clear()
        bookkeeper = BookKeeper()
        entry = bookkeeper.add(
            declared_account.short_entry(btc_usdt_perp, to_quantity(1)).tag("1h-c")
        )
        bookkeeper.add(
            declared_account.place_orders(
                [
                    *_plain_long_exit_then_short_exit(
                        declared_account, btc_usdt_perp, to_quantity(2), to_quantity(1)
                    ),
                    declared_account.long_entry(btc_usdt_perp, to_quantity(1)).tag(
                        "1h-c"
                    ),
                ]
            ),
            after=entry,
        )

        with caplog.at_level(logging.INFO):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )
        await _refresh(strategy_requirements, sim, declared_account, btc_usdt_perp)

        assert venue_arrivals == [
            (OrderSide.SELL, 1, False),
            (OrderSide.SELL, 2, False),
            (OrderSide.BUY, 1, True),
            (OrderSide.BUY, 1, False),
        ]
        assert _lines_at(caplog, logging.ERROR) == []
        assert await _held_steps(sim, btc_usdt_perp) == 0
        assert position_tracker.get(LONG_PROFILE) is None
        assert position_tracker.get(SHORT_PROFILE) is None

    async def test_a_reduce_only_exit_listed_first_ends_closed_once_the_entry_fills(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        venue_arrivals,
        caplog,
    ):
        await _hold_opposite_profiles(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            to_quantity(2),
            to_quantity(1),
        )
        venue_arrivals.clear()
        bookkeeper = BookKeeper()
        entry = bookkeeper.add(
            declared_account.short_entry(btc_usdt_perp, to_quantity(1)).tag("1h-c")
        )
        bookkeeper.add(
            declared_account.place_orders(
                _short_exit_then_plain_long_exit(
                    declared_account, btc_usdt_perp, to_quantity(2), to_quantity(1)
                )
            ),
            after=entry,
        )

        with caplog.at_level(logging.INFO):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )
        await _refresh(strategy_requirements, sim, declared_account, btc_usdt_perp)

        assert venue_arrivals == [
            (OrderSide.SELL, 1, False),
            (OrderSide.SELL, 2, False),
            (OrderSide.BUY, 1, True),
        ]
        assert _lines_at(caplog, logging.ERROR) == []
        assert "is cut by" not in caplog.text
        assert await _held_steps(sim, btc_usdt_perp) == -1
        assert position_tracker.get(LONG_PROFILE) is None
        assert position_tracker.get(SHORT_PROFILE) is None


class TestAnEntryLeavingItsBatchWithTheExits:
    @pytest.mark.parametrize(
        "exits",
        [
            pytest.param(
                _plain_long_exit_then_short_exit, id="the plain long exit listed first"
            ),
            pytest.param(
                _short_exit_then_plain_long_exit,
                id="the reduce-only short exit listed first",
            ),
        ],
    )
    async def test_the_resting_exit_of_its_batch_is_sized_from_its_fill(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        caplog,
        exits,
    ):
        await _hold_opposite_profiles(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            to_quantity(1),
            to_quantity(1),
        )
        bookkeeper = _one_batch(
            declared_account,
            [
                *_entry_of_the_third_profile_after(
                    declared_account, btc_usdt_perp, exits
                ),
                _take_profit_of_the_third_profile(declared_account, btc_usdt_perp),
            ],
        )

        with caplog.at_level(logging.INFO):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )
        await _refresh(strategy_requirements, sim, declared_account, btc_usdt_perp)

        assert _lines_at(caplog, logging.WARNING) == []
        assert await _resting(sim, btc_usdt_perp) == [(_ENTRY_STEPS, True)]
        assert await _held_steps(sim, btc_usdt_perp) == _ENTRY_STEPS
        assert position_tracker.get(LONG_PROFILE) is None
        assert position_tracker.get(SHORT_PROFILE) is None

    async def test_its_resting_exit_is_sized_from_a_fill_larger_than_the_exits(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        caplog,
    ):
        await _hold_opposite_profiles(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            to_quantity(1),
            to_quantity(1),
        )
        bookkeeper = _one_batch(
            declared_account,
            [
                *_short_exit_then_plain_long_exit(
                    declared_account, btc_usdt_perp, to_quantity(1), to_quantity(1)
                ),
                declared_account.long_entry(
                    btc_usdt_perp, to_quantity(_LARGER_ENTRY_STEPS)
                ).tag("1h-c"),
                declared_account.long_exit(
                    btc_usdt_perp, to_quantity(_LARGER_ENTRY_STEPS)
                )
                .limit(price=_TAKE_PROFIT_PRICE)
                .tag("1h-c"),
            ],
        )

        with caplog.at_level(logging.INFO):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )
        await _refresh(strategy_requirements, sim, declared_account, btc_usdt_perp)

        assert _lines_at(caplog, logging.WARNING) == []
        assert await _resting(sim, btc_usdt_perp) == [(_LARGER_ENTRY_STEPS, True)]
        assert await _held_steps(sim, btc_usdt_perp) == _LARGER_ENTRY_STEPS

    async def test_a_resting_exit_booked_after_its_batch_is_sized_from_its_fill(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        caplog,
    ):
        await _hold_opposite_profiles(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            to_quantity(1),
            to_quantity(1),
        )
        bookkeeper = _one_batch(
            declared_account,
            _entry_of_the_third_profile_after(
                declared_account, btc_usdt_perp, _plain_long_exit_then_short_exit
            ),
        )
        bookkeeper.add(
            _take_profit_of_the_third_profile(declared_account, btc_usdt_perp)
        )

        with caplog.at_level(logging.INFO):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )
        await _refresh(strategy_requirements, sim, declared_account, btc_usdt_perp)

        assert _lines_at(caplog, logging.WARNING) == []
        assert await _resting(sim, btc_usdt_perp) == [(_ENTRY_STEPS, True)]
        assert await _held_steps(sim, btc_usdt_perp) == _ENTRY_STEPS
        assert position_tracker.get(LONG_PROFILE) is None
        assert position_tracker.get(SHORT_PROFILE) is None

    async def test_an_exit_staying_behind_it_is_sized_from_its_fill(
        self,
        sim,
        declared_account,
        btc_usdt_perp,
        strategy_requirements,
        position_tracker,
        venue_arrivals,
        caplog,
    ):
        await _hold_opposite_profiles(
            strategy_requirements,
            sim,
            declared_account,
            btc_usdt_perp,
            to_quantity(1),
            to_quantity(1),
        )
        venue_arrivals.clear()
        bookkeeper = BookKeeper()
        batch = bookkeeper.add(
            declared_account.place_orders(
                [
                    declared_account.long_exit(
                        btc_usdt_perp, to_quantity(1), reduce_only=False
                    ).tag("1h-a"),
                    declared_account.short_exit(
                        btc_usdt_perp, to_quantity(3), reduce_only=False
                    ).tag("1h-b"),
                    declared_account.short_entry(btc_usdt_perp, to_quantity(1)).tag(
                        "1h-c"
                    ),
                ]
            )
        )
        bookkeeper.add(
            declared_account.long_exit(btc_usdt_perp, to_quantity(2)).tag("1h-b"),
            after=batch,
        )

        with caplog.at_level(logging.INFO):
            await _plan_and_fill(
                strategy_requirements, sim, declared_account, btc_usdt_perp, bookkeeper
            )

        assert venue_arrivals == [
            (OrderSide.SELL, 1, False),
            (OrderSide.BUY, 1, True),
            (OrderSide.SELL, 1, False),
            (OrderSide.BUY, 1, True),
            (OrderSide.BUY, 1, False),
            (OrderSide.SELL, 1, True),
        ]
        assert _lines_at(caplog, logging.ERROR) == []
        assert await _held_steps(sim, btc_usdt_perp) == 0


@pytest.fixture
def position_tracker(
    strategy_requirements: StrategyRequirements,
    declared_account: FuturesAccount,
    btc_usdt_perp: Symbol,
) -> PositionTracker:
    return strategy_requirements.tracker.add(
        declared_account,
        symbols={
            LONG_PROFILE: btc_usdt_perp,
            SHORT_PROFILE: btc_usdt_perp,
            THIRD_PROFILE: btc_usdt_perp,
        },
        tags={
            LONG_PROFILE: profile_tag("1h", "a"),
            SHORT_PROFILE: profile_tag("1h", "b"),
            THIRD_PROFILE: profile_tag("1h", "c"),
        },
    )


@pytest.fixture
def batch_calls(sim: SimulationFixture, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The number of orders in each batch call the simulated venue receives."""
    calls: list[int] = []
    place_orders = sim.exchange.place_orders

    async def counted(requests: Sequence[Any]) -> Any:
        calls.append(len(requests))
        return await place_orders(requests)

    monkeypatch.setattr(sim.exchange, "place_orders", counted)
    return calls


def _one_batch(futures_account: FuturesAccount, orders: list[Any]) -> BookKeeper:
    bookkeeper = BookKeeper()
    bookkeeper.add(futures_account.place_orders(orders))
    return bookkeeper


async def _hold_opposite_profiles(
    strategy_requirements: StrategyRequirements,
    sim: SimulationFixture,
    futures_account: FuturesAccount,
    btc_usdt_perp: Symbol,
    long_held: float,
    short_held: float,
) -> None:
    await _hold_profiles(
        strategy_requirements,
        sim,
        futures_account,
        btc_usdt_perp,
        [
            futures_account.long_entry(btc_usdt_perp, long_held).tag("1h-a"),
            futures_account.short_entry(btc_usdt_perp, short_held).tag("1h-b"),
        ],
    )


async def _hold_profiles(
    strategy_requirements: StrategyRequirements,
    sim: SimulationFixture,
    futures_account: FuturesAccount,
    btc_usdt_perp: Symbol,
    entries: Iterable[Any],
) -> None:
    for entry in entries:
        bookkeeper = BookKeeper()
        bookkeeper.add(entry)
        await _plan_and_fill(
            strategy_requirements, sim, futures_account, btc_usdt_perp, bookkeeper
        )
    await _refresh(strategy_requirements, sim, futures_account, btc_usdt_perp)


async def _plan_and_fill(
    strategy_requirements: StrategyRequirements,
    sim: SimulationFixture,
    futures_account: FuturesAccount,
    btc_usdt_perp: Symbol,
    bookkeeper: BookKeeper,
) -> None:
    await plan_sends(
        strategy_requirements,
        await _account_snapshots(sim, futures_account, btc_usdt_perp),
        bookkeeper,
    )
    await execute_trading_actions(bookkeeper.list_actions())
    sim.simulate_on_current_ohlcvs(btc_usdt_perp, close=_PRICE)


async def _refresh(
    strategy_requirements: StrategyRequirements,
    sim: SimulationFixture,
    futures_account: FuturesAccount,
    btc_usdt_perp: Symbol,
) -> None:
    strategy_requirements.tracker.refresh_all(
        await _account_snapshots(sim, futures_account, btc_usdt_perp)
    )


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


async def _held_steps(sim: SimulationFixture, btc_usdt_perp: Symbol) -> StepCount:
    held = await sim.exchange.get_open_positions([btc_usdt_perp])
    return position_steps(held.get(btc_usdt_perp))


def _entry_of_the_third_profile_after(
    futures_account: FuturesAccount,
    btc_usdt_perp: Symbol,
    exits: Callable[[FuturesAccount, Symbol, float, float], list[Any]],
) -> list[Any]:
    return [
        *exits(futures_account, btc_usdt_perp, to_quantity(1), to_quantity(1)),
        futures_account.long_entry(btc_usdt_perp, to_quantity(_ENTRY_STEPS)).tag(
            "1h-c"
        ),
    ]


def _take_profit_of_the_third_profile(
    futures_account: FuturesAccount, btc_usdt_perp: Symbol
) -> Any:
    return (
        futures_account.long_exit(btc_usdt_perp, to_quantity(_ENTRY_STEPS))
        .limit(price=_TAKE_PROFIT_PRICE)
        .tag("1h-c")
    )


async def _resting(
    sim: SimulationFixture, btc_usdt_perp: Symbol
) -> list[tuple[StepCount, bool]]:
    return [
        (to_step_count(order.quantity), order.reduce_only)
        for order in await sim.exchange.get_open_orders(
            [btc_usdt_perp], with_triggers=True
        )
    ]


def _entry_of(
    futures_account: FuturesAccount, btc_usdt_perp: Symbol, tag: str, side: str
) -> Any:
    entry = (
        futures_account.long_entry if side == "long" else futures_account.short_entry
    )
    return entry(btc_usdt_perp, to_quantity(1)).tag(tag)


def _exit_of(
    futures_account: FuturesAccount,
    btc_usdt_perp: Symbol,
    tag: str,
    side: str,
    reduce_only: bool,
) -> Any:
    exit_order = (
        futures_account.long_exit if side == "long" else futures_account.short_exit
    )
    return exit_order(btc_usdt_perp, to_quantity(1), reduce_only=reduce_only).tag(tag)


def _still_held(
    position_tracker: PositionTracker, listed: list[tuple[str, str, bool]]
) -> list[str]:
    return [
        tag for tag, _, _ in listed if position_tracker.get(_PROFILES[tag]) is not None
    ]


def _lines_at(caplog: pytest.LogCaptureFixture, level: int) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.levelno >= level]
