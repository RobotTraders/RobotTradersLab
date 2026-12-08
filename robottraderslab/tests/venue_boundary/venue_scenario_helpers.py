import logging
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import MISSING, Field, dataclass, field, fields, is_dataclass, replace
from datetime import UTC, datetime
from enum import Enum
from functools import partial
from itertools import chain, count, groupby, permutations, product
from typing import override
from unittest.mock import Mock

import pandas as pd
from hypothesis.vendor.pretty import RepresentationPrinter
from venue_double_helpers import (
    BOOKING_FIELD,
    BOOKING_VENUE,
    BTC,
    BUY,
    CANDLE_LENGTH,
    ETH,
    FIRST_OPEN,
    PRICE,
    UNREPORTED,
    Arrival,
    CandleFill,
    Judging,
    OrderKind,
    OutsideClose,
    Refusal,
    ReleasedOrder,
    StrictVenue,
    VenueOptions,
    new_strict_venue,
    play_candle,
)

from robottraderslab import Symbol, TimeFrame
from robottraderslab.backtester.backtester import Backtester
from robottraderslab.exchanges import (
    Execution,
    OHLCVProviderProtocol,
    OrderSide,
    PositionSnapshot,
)
from robottraderslab.futures import (
    FuturesAccount,
    FuturesCloseBuilder,
    FuturesOrderBuilder,
)
from robottraderslab.live.livebot import LiveBot
from robottraderslab.strategies import (
    AccountSnapshot,
    AccountSnapshots,
    BaseExchangeAction,
    BookKeeper,
    OHLCVs,
    OrderFill,
    OrderProtocol,
    PositionSide,
    PositionTracker,
    StrategyProtocol,
    StrategyRequirements,
    TrackedPosition,
    TrackingId,
    profile_tag,
    tag_of,
)
from robottraderslab_core.engine import StepCount, position_steps, to_step_count

TIMEFRAME: TimeFrame = "1d"
UNIT = 1.0
STEPS_PER_UNIT = to_step_count(UNIT)
A = profile_tag(TIMEFRAME, "a")
B = profile_tag(TIMEFRAME, "b")
C = profile_tag(TIMEFRAME, "c")
D = profile_tag(TIMEFRAME, "d")
E = profile_tag(TIMEFRAME, "e")
PROFILE_TAGS = (A, B, C, D, E)
_TAG_NAMES = {A: "A", B: "B", C: "C", D: "D", E: "E"}
REDUCE_ONLY = True
PLAIN = False
OPENING_CANDLE = 0
CANDLE_UNDER_TEST = 1
CANDLE_COUNT = 2
LOOKBACK = CANDLE_COUNT + 1
BACKTEST_START = "2024-01-01"
_EVER = datetime.min.replace(tzinfo=UTC)
_FAR_BELOW = 0.5
TAKE_PROFIT_PRICE = 110.0
SHORT_TAKE_PROFIT_PRICE = 90.0
OPENING = "opening"
type Sent = tuple[OrderSide, float, bool, str | None]
type Send = tuple[OrderSide, float, bool, OrderKind]
type Runner = Callable[["Scenario"], Awaitable["Outcome"]]
type Builder = FuturesOrderBuilder | FuturesCloseBuilder


@dataclass
class Desk:
    """What the profiles book the scenario with on the candle under test.

    Attributes:
        account: The account every booking is made on.
        bookkeeper: The cycle's bookkeeper.
        tracked: Each profile's tracked position on each symbol as the cycle
            opens, by tag and symbol.
        open_orders: The orders resting on BTC as the cycle opens, as the
            account snapshot reports them.
        booked: The booked action of each booking that carries a label, by
            label, filled as the bookings are made.
        notified: Each fill a booking's `when_filled` callback was handed, as
            the profile's tag and the steps filled, in the order handed.
        numbers: Numbers each order the scenario books in booking order, from
            1, a batch's members in the batch's order.
    """

    account: FuturesAccount
    bookkeeper: BookKeeper
    tracked: Mapping[tuple[str, Symbol], TrackedPosition | None]
    open_orders: Sequence[OrderProtocol]
    notified: list[tuple[str, StepCount]]
    booked: dict[str, BaseExchangeAction] = field(default_factory=dict)
    numbers: Iterator[int] = field(default_factory=partial(count, 1))

    def named(self, builder: Builder, booking: "Booking") -> Builder:
        """The builder carrying the booking's name: its number and what it books."""
        return builder.params(
            BOOKING_VENUE,
            **{BOOKING_FIELD: f"#{next(self.numbers)} {booking.described()}"},
        )

    def notifying(self, builder: Builder, tag: str) -> Builder:
        """The builder carrying a `when_filled` callback that keeps each fill it is handed among the notified ones, under `tag`."""
        return builder.when_filled(partial(_keep_fill, self.notified, tag))


@dataclass(frozen=True)
class Booking:
    """One order a profile books in the cycle under test.

    Attributes:
        tag: The profile's tag, which the order carries.
        is_exit: Whether the order closes the profile's share.
        build: Starts the order from the account and the profile's tracked
            position.
        after: The labels of the earlier bookings the order is booked `after`;
            None books it without `after`, so it follows every action ahead of
            it, and `()` books it with an empty one.
        label: The name a later booking's `after` gives it; None when none
            does. A member of a batch is booked by its batch, so its own
            `after` and label are not read.
        units: The units the order books; None for a close, which books the
            share the profile holds.
        reduce_only: Whether the exit is booked reduce-only; an entry and a
            close are not.
        side: The side of an entry's order; None for an exit, whose side the
            share the profile holds decides.
        rests: Whether the order rests on the venue until a later price
            reaches it, a limit or a trigger, rather than executing at market.
        symbol: The symbol the order trades.
        notified: Whether the order carries a `when_filled` callback, whose
            fills the outcome reports.
        factory: The name of the function of this module that made the
            booking, which its text calls.
        arguments: The positional arguments that function was given, the
            label left out, which the text writes as a keyword.
        options: The keyword arguments that function was given beyond
            `reduce_only`, `after` and `label`, as names and values, each left
            at its default omitted, which the text writes and the equality
            compares; one naming `reduce_only` takes the place of the
            booking's own flag in the text.
    """

    tag: str
    is_exit: bool
    build: Callable[[FuturesAccount, TrackedPosition | None], Builder] = field(
        compare=False
    )
    after: tuple[str, ...] | None = None
    label: str | None = None
    units: int | None = None
    reduce_only: bool = PLAIN
    side: OrderSide | None = None
    rests: bool = False
    symbol: Symbol = BTC
    notified: bool = False
    factory: str = field(kw_only=True, compare=False)
    arguments: tuple[object, ...] = field(kw_only=True)
    options: tuple[tuple[str, object], ...] = field(default=(), kw_only=True)

    def __repr__(self) -> str:
        """The call of this module's function that makes the booking again."""
        keywords = {
            "reduce_only": REDUCE_ONLY if self.reduce_only else None,
            "after": self.after,
            "label": self.label,
            **dict(self.options),
        }
        return _call_text(
            self.factory,
            [
                *(_source(argument) for argument in self.arguments),
                *(
                    f"{name}={_source(value)}"
                    for name, value in keywords.items()
                    if value is not None
                ),
            ],
        )

    def book(self, desk: Desk) -> BaseExchangeAction:
        """Book the order after the booked actions its `after` names, and return the booked action."""
        return desk.bookkeeper.add(
            self.order_builder(desk), after=_named(self.after, desk.booked)
        )

    def described(self) -> str:
        """The profile's tag, what the booking books, and the symbol when it is not BTC."""
        what = f"{self.tag} {'exit' if self.is_exit else 'entry'}"
        return what if self.symbol == BTC else f"{what} on {self.symbol}"

    def listings(self) -> tuple["Booking", ...]:
        return (self,)

    def members(self) -> tuple["Booking", ...]:
        return (self,)

    def order_builder(self, desk: Desk) -> Builder:
        """The builder of the order, started from the profile's tracked position and carrying its tag, its name and, when it is notified, its callback."""
        builder = desk.named(
            self.build(desk.account, desk.tracked[(self.tag, self.symbol)]).tag(
                self.tag
            ),
            self,
        )
        return desk.notifying(builder, self.tag) if self.notified else builder


@dataclass(frozen=True, repr=False)
class Replacement(Booking):
    """A profile reshapes the take-profit it rests from before the cycle into the exit the booking starts, with `FuturesAccount.modify_order`."""

    def book(self, desk: Desk) -> BaseExchangeAction:
        """Book the modification of the profile's resting take-profit after the booked actions its `after` names, and return the booked action."""
        resting = [
            order
            for order in desk.open_orders
            if tag_of(order.client_order_id) == self.tag
        ]
        if len(resting) != 1:
            raise AssertionError(
                f"{self.tag} rests {len(resting)} orders as the cycle opens; the "
                "scenario replaces one"
            )
        return desk.bookkeeper.add(
            desk.account.modify_order(
                resting[0].order_id, _order_of(self.order_builder(desk))
            ),
            after=_named(self.after, desk.booked),
        )


@dataclass(frozen=True)
class Batch:
    """One batch of orders of several profiles booked through `FuturesAccount.place_orders`.

    Attributes:
        orders: The batch's members, in the order the batch lists them, each
            carrying its own profile's tag.
        after: As a booking's `after`.
        label: As a booking's label.
    """

    orders: tuple[Booking, ...]
    after: tuple[str, ...] | None = None
    label: str | None = None

    def __repr__(self) -> str:
        """The constructor call that makes the batch again."""
        return _dataclass_text(self)

    def book(self, desk: Desk) -> BaseExchangeAction:
        """Book the batch after the booked actions its `after` names, and return the booked action."""
        return desk.bookkeeper.add(
            desk.account.place_orders(
                [_order_of(order.order_builder(desk)) for order in self.orders]
            ),
            after=_named(self.after, desk.booked),
        )

    def described(self) -> str:
        return f"batch of {', '.join(order.described() for order in self.orders)}"

    def listings(self) -> tuple["Batch", ...]:
        """The batch under every order of its members, this one first."""
        return tuple(
            replace(self, orders=listed) for listed in permutations(self.orders)
        )

    def members(self) -> tuple[Booking, ...]:
        return self.orders


@dataclass(frozen=True)
class Cancel:
    """A profile cancels the orders it rests on BTC, with `FuturesAccount.cancel_orders` under its tag.

    Attributes:
        tag: The profile's tag, which the orders it cancels carry.
        label: As a booking's label.
    """

    tag: str
    label: str | None = None
    is_exit = False
    symbol = BTC

    def book(self, desk: Desk) -> BaseExchangeAction:
        """Book the cancel, and return the booked action."""
        return desk.bookkeeper.add(desk.account.cancel_orders(BTC, tag=self.tag))

    def described(self) -> str:
        return f"{self.tag} cancel"

    def listings(self) -> tuple["Cancel", ...]:
        return (self,)

    def members(self) -> tuple["Cancel", ...]:
        return (self,)


type Booked = Booking | Batch | Cancel


@dataclass(frozen=True)
class RestingOrder:
    """An order left resting on the venue: its profile's tag, its side, its size in units, its reduce-only flag, its kind and the price it rests at."""

    tag: str | None
    side: OrderSide
    units: float
    reduce_only: bool = REDUCE_ONLY
    kind: OrderKind = OrderKind.LIMIT
    price: float = TAKE_PROFIT_PRICE


@dataclass(frozen=True)
class EndState:
    """Each profile's share and the venue's position, in units, and the orders left resting on the venue, in the order of their text.

    Attributes:
        resting: The orders left resting, compared whatever order the venue
            lists them in.
    """

    shares: Mapping[str, float]
    venue: float
    resting: tuple[RestingOrder, ...] = ()


@dataclass(frozen=True)
class Scenario:
    """A cycle of stacked profiles on BTC and what the venue must end holding.

    Attributes:
        held: The units each profile holds before the cycle, signed; a profile
            named nowhere holds nothing.
        bookings: What the profiles book in the cycle, in booking order: single
            orders, batches and cancels.
        end: The state the cycle must leave; None for a generated scenario,
            held to the invariants alone, which `assert_end_state` refuses.
        sends: The orders the venue must receive from each profile, in
            arrival order, as side, units, reduce-only flag and kind; a
            profile named nowhere sends nothing, and None asserts none.
        precedences: Pairs of profiles, each meaning that the venue judges
            every order of the first before every order of the second.
        venue: How the venue answers the cycle.
        resting: The units each profile rests before the cycle as a buy
            limit entry far below the price, which never fills; a profile
            named nowhere rests nothing.
        resting_exits: The units each profile rests before the cycle as a
            reduce-only take-profit closing its share, above the price for a
            long and below it for a short; a profile named nowhere rests none,
            and one named here holds a share.
        later_prices: The price each candle after the candle under test
            trades flat at, in order; the venue plays them with nothing more
            booked, so that an order resting from the cycle fills on the first
            of them that reaches its price.
        eth_held: The units each profile holds on ETH before the cycle,
            signed; a profile named nowhere holds nothing there.
        unreported: The units the venue holds long on BTC before the cycle
            from a fill its reads of the executions never report, as one
            older than any window it serves, so that the tracker cannot
            anchor BTC.
        positions_declared: Whether the account declares its positions, and
            the strategy tracks its profiles; an account declaring none books
            each profile's share as the scenario holds it.
        minimum_order_value: The minimum order value the venue trades under;
            None for none.
        restricted_to_exits: Whether the live cycle under test runs BTC in exit-only
            mode, which the backtest has no counterpart of.
        open_orders_declared: Whether the account declares its open orders,
            which a replacement of a resting take-profit reads.
    """

    held: Mapping[str, int]
    bookings: tuple[Booked, ...]
    end: EndState | None = None
    sends: Mapping[str, tuple[Send, ...]] | None = None
    precedences: tuple[tuple[str, str], ...] = ()
    venue: VenueOptions = VenueOptions()
    resting: Mapping[str, int] = field(default_factory=dict)
    resting_exits: Mapping[str, int] = field(default_factory=dict)
    later_prices: tuple[float, ...] = ()
    eth_held: Mapping[str, int] = field(default_factory=dict)
    unreported: int = 0
    positions_declared: bool = True
    minimum_order_value: float | None = None
    restricted_to_exits: bool = False
    open_orders_declared: bool = True

    def __repr__(self) -> str:
        """The constructor call that makes the scenario again, each field left at its default omitted.

        A profile's tag is written as the name this module gives it, a side
        as `BUY` or `SELL`, and a booking as the call of the function that
        made it, so the text is pasted into a test as it is.
        """
        return _dataclass_text(self)

    def prices(self) -> tuple[float, ...]:
        """The price each candle of the run trades flat at: the opening candle and the candle under test at the base price, then the later prices."""
        return (PRICE,) * CANDLE_COUNT + self.later_prices

    def symbols(self) -> tuple[Symbol, ...]:
        """The symbols the scenario trades: BTC, and ETH when a profile holds some there or a booking trades it."""
        trades_eth = bool(self.eth_held) or any(
            member.symbol == ETH for member in self.members()
        )
        return (BTC, ETH) if trades_eth else (BTC,)

    def members(self) -> list[Booking | Cancel]:
        """Every single order and cancel the scenario books, each batch's members included, in booking order."""
        return list(chain.from_iterable(booked.members() for booked in self.bookings))

    def booked_exit_steps(self, tag: str) -> StepCount:
        """The steps the profile's exits on BTC book, a close booking the share the profile holds."""
        return sum(
            _booked_steps(member, self.held.get(tag, 0))
            for member in self.members()
            if isinstance(member, Booking)
            and member.tag == tag
            and member.is_exit
            and member.symbol == BTC
        )

    def waited_on(self) -> list[set[int]]:
        """For each booking, the positions of the bookings it waits on, followed transitively.

        A booking with no `after` waits on every booking ahead of it, one
        with `after=()` on none, and one naming labels on those bookings and
        on what they wait on.
        """
        labelled: dict[str, int] = {}
        waited_on: list[set[int]] = []
        for index, booked in enumerate(self.bookings):
            after = None if isinstance(booked, Cancel) else booked.after
            waited_on.append(
                set(range(index))
                if after is None
                else _closure(after, labelled, waited_on)
            )
            if booked.label is not None:
                labelled[booked.label] = index
        return waited_on

    def _repr_pretty_(self, printer: RepresentationPrinter, cycle: bool) -> None:
        """Print the scenario as its constructor call where Hypothesis reports an example, in place of its fields."""
        printer.text(repr(self))


@dataclass(frozen=True)
class Outcome:
    """What a runner observed of the cycle under test.

    Attributes:
        arrivals: The orders the venue received in the cycle, in arrival order.
        refusals: The orders the venue refused in the cycle.
        shares: Each profile's tracked share once the tracker is refreshed
            again after the cycle, in steps.
        unowned_steps: The share no profile owns: the signed steps of the
            fills no profile's tag carries, a fill of them that takes the
            venue's net to or through flat clearing every share standing and
            leaving only what it opens beyond flat.
        venue_steps: The venue's signed position after the cycle, in steps.
        records: The log records at WARNING and above of the cycle.
        fills: Every fill of the run, the opening ones included.
        outside_closes: The positions the venue closed outside the engine in
            the cycle.
        open_orders: The orders resting on the venue after the cycle and the
            later candles.
        candle_fills: The fills of orders resting on the venue that the later
            candles made, in the order made.
        released: The resting reduce-only limits the venue cancelled in the
            cycle to place a reduce-only order the position held back under
            them, when its options lock the position.
        eth_venue_steps: The venue's signed position on ETH after the cycle,
            in steps.
        position_reads: The reads of the positions the venue was asked for
            from the moment the scenario was booked to the end of the cycle
            under test and, in the backtest, of the cycles of the later
            candles.
        fill_reads: The reads of each order's fill the cycle made, by order id.
        notified: Each fill a `when_filled` callback was handed, as the
            profile's tag and the steps filled.
    """

    arrivals: tuple[Arrival, ...]
    refusals: tuple[Refusal, ...]
    shares: Mapping[str, StepCount]
    unowned_steps: StepCount
    venue_steps: StepCount
    records: tuple[logging.LogRecord, ...]
    fills: tuple[Execution, ...]
    outside_closes: tuple[OutsideClose, ...]
    open_orders: tuple[OrderProtocol, ...]
    candle_fills: tuple[CandleFill, ...]
    released: tuple[ReleasedOrder, ...]
    eth_venue_steps: StepCount
    position_reads: int
    fill_reads: Mapping[str, int]
    notified: tuple[tuple[str, StepCount], ...]

    def end_state(self) -> EndState:
        return EndState(
            shares={tag: steps / STEPS_PER_UNIT for tag, steps in self.shares.items()},
            venue=self.venue_steps / STEPS_PER_UNIT,
            resting=in_text_order(_resting(order) for order in self.open_orders),
        )

    def judged_before(self, first: str, second: str) -> bool:
        """Whether the venue judged every order of `first` before every order of `second`, each having sent one."""
        first_ranks = self._ranks_of(first)
        second_ranks = self._ranks_of(second)
        return (
            bool(first_ranks)
            and bool(second_ranks)
            and max(first_ranks) < min(second_ranks)
        )

    def sends(self) -> dict[str, list[Send]]:
        """Each profile's orders but its resends, in arrival order, as side, units, reduce-only flag and kind."""
        sends: dict[str, list[Send]] = {}
        for arrival in self.arrivals:
            if not arrival.resend:
                sends.setdefault(str(arrival.tag), []).append(
                    (
                        arrival.side,
                        arrival.steps / STEPS_PER_UNIT,
                        arrival.reduce_only,
                        arrival.kind,
                    )
                )
        return sends

    def sent(self) -> list[Sent]:
        """Each arrival but a resend as side, units, reduce-only flag and tag."""
        return [
            (
                arrival.side,
                arrival.steps / STEPS_PER_UNIT,
                arrival.reduce_only,
                arrival.tag,
            )
            for arrival in self.arrivals
            if not arrival.resend
        ]

    def _ranks_of(self, tag: str) -> list[int]:
        return [
            arrival.judged_as
            for arrival in self.arrivals
            if arrival.tag == tag and arrival.judged_as is not None
        ]


class Outcomes:
    """The outcome of each scenario under each runner, run on its first request and kept for every later one.

    A scenario and a runner are told apart by identity, so the module's own
    scenario and runner objects are the keys; an outcome is only read.
    """

    def __init__(self) -> None:
        self._kept: dict[tuple[int, int], Outcome] = {}

    async def of(self, scenario: "Scenario", run: Runner) -> Outcome:
        """The scenario's outcome under `run`, run the first time it is asked for."""
        key = (id(scenario), id(run))
        if key not in self._kept:
            self._kept[key] = await run(scenario)
        return self._kept[key]


class StackedProfiles(StrategyProtocol):
    """Five tracked profiles of one strategy on BTC, and on ETH when the scenario trades it, booking a scenario.

    On the opening candle each profile opens its share with a market order
    under its tag; on the candle under test the scenario's bookings are made.
    Each profile's share after the cycle is read by one tracker the
    strategy keeps apart from its requirements, which hold no tracker when
    the account declares no positions.
    """

    market_type = "futures"

    def __init__(
        self,
        account: FuturesAccount,
        scenario: Scenario,
        on_cycle_under_test: Callable[[], None],
    ) -> None:
        self._account = account
        self._scenario = scenario
        self._on_cycle_under_test = on_cycle_under_test
        self._reading = StrategyRequirements()
        self._tracker: PositionTracker | None = None
        self._reading_tracker: PositionTracker | None = None
        self._booked_scenario = False
        self._notified: list[tuple[str, StepCount]] = []

    @property
    def booked_scenario(self) -> bool:
        """Whether every booking of the scenario was made on the candle under test."""
        return self._booked_scenario

    @property
    def notified(self) -> tuple[tuple[str, StepCount], ...]:
        """Each fill a booking's `when_filled` callback was handed, as the profile's tag and the steps filled."""
        return tuple(self._notified)

    async def setup(self, requirements: StrategyRequirements) -> None:
        symbols = self._scenario.symbols()
        for symbol in symbols:
            requirements.ohlcv.add(symbol, TIMEFRAME, lookback=LOOKBACK)
        requirements.account.add(
            self._account,
            symbols=list(symbols),
            positions=self._scenario.positions_declared,
            open_orders=self._scenario.open_orders_declared,
            executions=True,
        )
        if self._scenario.positions_declared:
            self._tracker = _tracking(requirements, self._account, symbols)
        self._reading.account.add(
            self._account, symbols=list(symbols), positions=True, executions=True
        )
        self._reading_tracker = _tracking(self._reading, self._account, symbols)

    def generate_trading_signals(self, ohlcvs: OHLCVs) -> None:
        pass

    def book_trading_actions(
        self,
        ohlcvs: OHLCVs,
        account_snapshots: AccountSnapshots,
        timestamp: datetime,
        bookkeeper: BookKeeper,
        triggered_timeframes: list[TimeFrame],
    ) -> None:
        if timestamp == close_of(OPENING_CANDLE):
            self._open_shares(bookkeeper)
        elif timestamp == close_of(CANDLE_UNDER_TEST):
            self._on_cycle_under_test()
            self._book_scenario(bookkeeper, self._open_orders(account_snapshots))
            self._booked_scenario = True

    def refreshed_shares(
        self,
        positions: dict[Symbol, PositionSnapshot],
        executions: list[Execution],
    ) -> dict[str, StepCount]:
        """Refresh the tracker on what the venue holds and has filled, and read each profile's share."""
        account_snapshots = AccountSnapshots(
            {
                self._account.name: AccountSnapshot(
                    account_name=self._account.name,
                    positions=positions,
                    executions=executions,
                    executions_declared=True,
                )
            }
        )
        self._reading.tracker.refresh_all(account_snapshots)
        reading = self._reading_tracker
        if reading is None:
            raise AssertionError("the shares were read before the strategy's setup ran")
        return {
            tag: position_steps(reading.get(_tracking_id(tag, BTC)))
            for tag in PROFILE_TAGS
        }

    def _open_shares(self, bookkeeper: BookKeeper) -> None:
        for symbol, held in (
            (BTC, self._scenario.held),
            (ETH, self._scenario.eth_held),
        ):
            for tag, units in held.items():
                bookkeeper.add(
                    _opening(_opening_entry(self._account, symbol, units).tag(tag))
                )
        if self._scenario.unreported:
            unreported = _opening_entry(self._account, BTC, self._scenario.unreported)
            bookkeeper.add(_opening(unreported.tag(UNREPORTED)))
        for tag, units in self._scenario.resting.items():
            bookkeeper.add(_opening(_far_limit_entry(self._account, units).tag(tag)))
        for tag, units in self._scenario.resting_exits.items():
            side = _held_side(self._scenario.held.get(tag, 0), tag)
            take_profit = _resting_exit(
                side,
                units * UNIT,
                OrderKind.LIMIT,
                REDUCE_ONLY,
                _take_profit_price(side),
                self._account,
                None,
            )
            bookkeeper.add(_opening(take_profit.tag(tag)))

    def _book_scenario(
        self, bookkeeper: BookKeeper, open_orders: Sequence[OrderProtocol]
    ) -> None:
        desk = Desk(
            account=self._account,
            bookkeeper=bookkeeper,
            tracked=self._tracked(),
            open_orders=open_orders,
            notified=self._notified,
        )
        for booking in self._scenario.bookings:
            action = booking.book(desk)
            if booking.label is not None:
                desk.booked[booking.label] = action

    def _open_orders(self, account_snapshots: AccountSnapshots) -> list[OrderProtocol]:
        if not self._scenario.open_orders_declared:
            return []
        return account_snapshots.of(self._account).open_orders(BTC)

    def _tracked(self) -> dict[tuple[str, Symbol], TrackedPosition | None]:
        if self._reading_tracker is None:
            raise AssertionError("the strategy was booked before its setup ran")
        tracker = self._tracker
        if tracker is None:
            return {
                (tag, symbol): _held_position(held.get(tag, 0))
                for symbol, held in (
                    (BTC, self._scenario.held),
                    (ETH, self._scenario.eth_held),
                )
                for tag in PROFILE_TAGS
            }
        return {
            (tag, symbol): tracker.get(_tracking_id(tag, symbol))
            for symbol in self._scenario.symbols()
            for tag in PROFILE_TAGS
        }


def close_of(candle: int) -> datetime:
    return FIRST_OPEN + (candle + 1) * CANDLE_LENGTH


def closes(
    tag: str, label: str | None = None, *, after: tuple[str, ...] | None = None
) -> Booking:
    """The profile closes its tracked share, under `label` when a later booking names it."""
    return Booking(
        tag=tag,
        is_exit=True,
        build=_close_tracked,
        after=after,
        label=label,
        factory="closes",
        arguments=(tag,),
    )


def exits(
    tag: str,
    units: int,
    *,
    reduce_only: bool = PLAIN,
    after: tuple[str, ...] | None = None,
    label: str | None = None,
    stop_loss: float | None = None,
    take_profit: float | None = None,
    notified: bool = False,
    symbol: Symbol = BTC,
) -> Booking:
    """The profile, which holds a share on `symbol`, exits `units` of its tracked share with `long_exit` or `short_exit`, booked without reduce-only unless stated, carrying a stop-loss at `stop_loss` and a take-profit at `take_profit` when given and a `when_filled` callback when notified."""
    return Booking(
        tag=tag,
        is_exit=True,
        build=partial(
            _exit, symbol, units * UNIT, reduce_only, (stop_loss, take_profit)
        ),
        after=after,
        label=label,
        units=units,
        reduce_only=reduce_only,
        symbol=symbol,
        notified=notified,
        factory="exits",
        arguments=(tag, units),
        options=_given(
            stop_loss=stop_loss,
            take_profit=take_profit,
            notified=notified or None,
            symbol=None if symbol == BTC else symbol,
        ),
    )


def closes_position(
    tag: str, closing_ratio: float, label: str | None = None
) -> Booking:
    """The profile closes `closing_ratio` of the position the venue holds on BTC with `close_position`, which reads that position when it runs, under `label` when a later booking names it."""
    return Booking(
        tag=tag,
        is_exit=True,
        build=partial(_close_position, closing_ratio),
        label=label,
        reduce_only=REDUCE_ONLY,
        factory="closes_position",
        arguments=(tag, closing_ratio),
        options=(("reduce_only", None),),
    )


def resting_exit(
    tag: str,
    closes: PositionSide,
    units: int,
    *,
    kind: OrderKind = OrderKind.LIMIT,
    price: float | None = None,
    reduce_only: bool = REDUCE_ONLY,
    after: tuple[str, ...] | None = None,
    label: str | None = None,
) -> Booking:
    """The profile rests an exit of `units` closing the `closes` side at `price`, as a limit order or behind a trigger at that price, booked reduce-only unless stated.

    The side closed is stated, so that the exit may be booked from flat
    beside the entry that opens that side. With no price the exit rests at
    the take-profit price of its side, above the price for a long and below
    it for a short.
    """
    resting_price = _take_profit_price(closes) if price is None else price
    return Booking(
        tag=tag,
        is_exit=True,
        build=partial(
            _resting_exit, closes, units * UNIT, kind, reduce_only, resting_price
        ),
        after=after,
        label=label,
        units=units,
        reduce_only=reduce_only,
        rests=True,
        factory="resting_exit",
        arguments=(tag, closes, units),
        options=_given(
            kind=None if kind is OrderKind.LIMIT else kind,
            price=price,
            reduce_only=reduce_only,
        ),
    )


def replaces_resting_exit(
    tag: str, closes: PositionSide, units: int, *, reduce_only: bool = PLAIN
) -> Replacement:
    """The profile reshapes the take-profit it rests from before the cycle into a limit exit of `units` closing the `closes` side at the take-profit price of that side, booked without reduce-only unless stated."""
    return Replacement(
        tag=tag,
        is_exit=True,
        build=partial(
            _resting_exit,
            closes,
            units * UNIT,
            OrderKind.LIMIT,
            reduce_only,
            _take_profit_price(closes),
        ),
        units=units,
        reduce_only=reduce_only,
        rests=True,
        factory="replaces_resting_exit",
        arguments=(tag, closes, units),
        options=(("reduce_only", reduce_only),),
    )


def market_entry(
    tag: str,
    side: OrderSide,
    units: int,
    label: str | None = None,
    *,
    after: tuple[str, ...] | None = None,
    symbol: Symbol = BTC,
) -> Booking:
    """The profile opens `units` on `side` of `symbol` with a market order, under `label` when a later booking names it."""
    return Booking(
        tag=tag,
        is_exit=False,
        build=partial(_market_entry, symbol, side, units * UNIT),
        after=after,
        label=label,
        units=units,
        side=side,
        symbol=symbol,
        factory="market_entry",
        arguments=(tag, side, units),
        options=_given(symbol=None if symbol == BTC else symbol),
    )


def resting_entry(tag: str, units: int) -> Booking:
    """The profile rests a buy limit entry of `units` far below the price, which never fills."""
    return Booking(
        tag=tag,
        is_exit=False,
        build=partial(_resting_entry, units),
        units=units,
        side=BUY,
        rests=True,
        factory="resting_entry",
        arguments=(tag, units),
    )


def in_text_order(orders: Iterable[RestingOrder]) -> tuple[RestingOrder, ...]:
    """The resting orders in the order of their text, so that two lists of the same orders compare equal."""
    return tuple(sorted(orders, key=repr))


def waiting_on_nothing(booking: Booking) -> Booking:
    """The booking made with `after=()`, so that it waits for no other action."""
    return replace(booking, after=())


def reorderings(scenario: Scenario) -> list[Scenario]:
    """The scenario under every other order of its bookings and of each batch's members, held to the same expectations."""
    return [
        replace(scenario, bookings=listing)
        for listing in chain.from_iterable(
            _member_listings(order) for order in permutations(scenario.bookings)
        )
        if listing != scenario.bookings
    ]


def booking_order(scenario: Scenario) -> str:
    """Each booking of the scenario as its tag and what it books, each batch's members in its order, in booking order."""
    return ", ".join(booked.described() for booked in scenario.bookings)


def calls_of(outcome: Outcome) -> list[list[tuple[str | None, OrderSide, float, bool]]]:
    """The calls the venue received but the resends, in arrival order, each as its orders' tag, side, units and reduce-only flag."""
    sent = [arrival for arrival in outcome.arrivals if not arrival.resend]
    return [
        [
            (
                arrival.tag,
                arrival.side,
                arrival.steps / STEPS_PER_UNIT,
                arrival.reduce_only,
            )
            for arrival in arrivals
        ]
        for _, arrivals in groupby(sent, key=lambda arrival: arrival.call)
    ]


async def run_in_backtest(scenario: Scenario) -> Outcome:
    """Run the scenario through the backtester over daily candles each flat at its price.

    Raises:
        AssertionError: If the scenario runs in exit-only mode, which the
            backtest has no counterpart of.
    """
    if scenario.restricted_to_exits:
        raise AssertionError("exit-only mode is the live cycle's alone")
    venue = new_strict_venue(scenario.minimum_order_value)
    log = _RecordsAtWarning()
    strategy = StackedProfiles(
        FuturesAccount(venue),
        scenario,
        partial(_open_cycle_under_test, venue, scenario.venue, log),
    )
    backtester = Backtester(
        strategy,
        venue.simulation_engine,
        _candle_provider(scenario.prices()),
        venue.fill_recorder,
        BACKTEST_START,
        _backtest_end(len(scenario.prices())),
    )
    with _recording(log):
        await backtester.run()
    return await _outcome(venue, strategy, log)


async def run_in_live_cycles(
    scenario: Scenario, judging: Judging = Judging.IN_ARRIVAL_ORDER
) -> Outcome:
    """Run the scenario as one live cycle per candle, each built afresh as its own process would, then let the venue play the later candles with no cycle.

    Args:
        judging: The order the venue judges the orders in flight together in,
            in the cycle under test.
    """
    venue = new_strict_venue(scenario.minimum_order_value)
    log = _RecordsAtWarning()
    options = replace(scenario.venue, judging=judging)
    with _recording(log):
        strategies = [
            await _run_live_cycle(venue, scenario, options, log, candle)
            for candle in range(CANDLE_COUNT)
        ]
    for candle, price in enumerate(scenario.later_prices, start=CANDLE_COUNT):
        play_candle(venue, candle, price)
    strategy = strategies[-1]
    return await _outcome(venue, strategy, log)


class _RecordsAtWarning(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.records: list[logging.LogRecord] = []

    @override
    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@contextmanager
def _recording(log: _RecordsAtWarning) -> Iterator[None]:
    root = logging.getLogger()
    root.addHandler(log)
    try:
        yield
    finally:
        root.removeHandler(log)


def _open_cycle_under_test(
    venue: StrictVenue, options: VenueOptions, log: _RecordsAtWarning
) -> None:
    venue.watch(options)
    log.records.clear()


def _candle_provider(prices: Sequence[float]) -> Mock:
    provider = Mock(spec=OHLCVProviderProtocol)
    provider.fetch_ohlcv.return_value = _flat_candles(prices)
    return provider


def _flat_candles(prices: Sequence[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "open": prices,
            "high": prices,
            "low": prices,
            "close": prices,
            "volume": [1000.0] * len(prices),
        },
        index=pd.date_range(FIRST_OPEN, periods=len(prices), freq="1D"),
    )


def _backtest_end(candle_count: int) -> str:
    return (FIRST_OPEN + candle_count * CANDLE_LENGTH).strftime("%Y-%m-%d")


async def _run_live_cycle(
    venue: StrictVenue,
    scenario: Scenario,
    options: VenueOptions,
    log: _RecordsAtWarning,
    candle: int,
) -> StackedProfiles:
    strategy = StackedProfiles(
        FuturesAccount(venue),
        scenario,
        partial(_open_cycle_under_test, venue, options, log),
    )
    play_candle(venue, candle)
    restricted = scenario.restricted_to_exits and candle == CANDLE_UNDER_TEST
    bot = LiveBot(
        strategy,
        _candle_provider(scenario.prices()[: candle + 1]),
        clock=partial(close_of, candle),
        exit_only_symbols=frozenset({BTC}) if restricted else frozenset(),
    )
    await bot.run()
    return strategy


async def _outcome(
    venue: StrictVenue, strategy: StackedProfiles, log: _RecordsAtWarning
) -> Outcome:
    if not strategy.booked_scenario:
        raise AssertionError(
            "the cycle under test did not book the scenario; its records at "
            f"WARNING and above: {[record.getMessage() for record in log.records]}"
        )
    position_reads = venue.position_reads
    positions = venue.simulation_engine.open_positions
    fills = [
        execution
        for execution in venue.simulation_engine.get_executions_since(_EVER)
        if execution.symbol == BTC
    ]
    return Outcome(
        arrivals=tuple(venue.arrivals),
        refusals=tuple(venue.refusals),
        shares=strategy.refreshed_shares(
            positions, await venue.get_executions_since(_EVER, [BTC])
        ),
        unowned_steps=_unowned_steps(fills),
        venue_steps=position_steps(positions.get(BTC)),
        records=tuple(log.records),
        fills=tuple(fills),
        outside_closes=tuple(venue.outside_closes),
        open_orders=tuple(await venue.get_open_orders([BTC])),
        candle_fills=tuple(venue.candle_fills()),
        released=tuple(venue.released),
        eth_venue_steps=position_steps(positions.get(ETH)),
        position_reads=position_reads,
        fill_reads=dict(venue.fill_reads),
        notified=strategy.notified,
    )


def _resting(order: OrderProtocol) -> RestingOrder:
    trigger_price = order.trigger_price
    price = order.limit_price if trigger_price is None else trigger_price
    if price is None:
        raise AssertionError(f"{order} rests at no price")
    return RestingOrder(
        tag=tag_of(order.client_order_id),
        side=order.side,
        units=to_step_count(order.quantity) / STEPS_PER_UNIT,
        reduce_only=bool(order.reduce_only),
        kind=OrderKind.LIMIT if trigger_price is None else OrderKind.TRIGGER,
        price=price,
    )


def _unowned_steps(executions: Sequence[Execution]) -> StepCount:
    net_steps = 0
    unowned_steps = 0
    for execution in executions:
        before_steps = net_steps
        net_steps += _signed_steps(execution)
        if tag_of(execution.client_order_id) in PROFILE_TAGS:
            continue
        if _reaches_flat(before_steps, net_steps):
            unowned_steps = net_steps
        else:
            unowned_steps += _signed_steps(execution)
    return unowned_steps


def _reaches_flat(before_steps: StepCount, after_steps: StepCount) -> bool:
    return before_steps != 0 and before_steps * after_steps <= 0


def _signed_steps(execution: Execution) -> StepCount:
    steps = to_step_count(execution.quantity)
    return steps if execution.side is BUY else -steps


def _tracking(
    requirements: StrategyRequirements,
    account: FuturesAccount,
    symbols: Sequence[Symbol],
) -> PositionTracker:
    ids = {
        _tracking_id(tag, symbol): (tag, symbol)
        for symbol in symbols
        for tag in PROFILE_TAGS
    }
    return requirements.tracker.add(
        account,
        symbols={tracking_id: symbol for tracking_id, (_, symbol) in ids.items()},
        tags={tracking_id: tag for tracking_id, (tag, _) in ids.items()},
    )


def _tracking_id(tag: str, symbol: Symbol) -> TrackingId:
    return TrackingId(f"{symbol}@{tag}")


def _held_side(units: int, tag: str) -> PositionSide:
    if units == 0:
        raise AssertionError(
            f"the scenario rests a take-profit for {tag}, which holds nothing"
        )
    return PositionSide.LONG if units > 0 else PositionSide.SHORT


def _take_profit_price(closes: PositionSide) -> float:
    return TAKE_PROFIT_PRICE if closes is PositionSide.LONG else SHORT_TAKE_PROFIT_PRICE


def _held_position(units: int) -> TrackedPosition | None:
    if units == 0:
        return None
    side = PositionSide.LONG if units > 0 else PositionSide.SHORT
    return TrackedPosition(side, abs(units) * UNIT)


async def _keep_fill(
    notified: list[tuple[str, StepCount]],
    tag: str,
    _: object,
    fill: OrderFill | None,
) -> None:
    notified.append((tag, 0 if fill is None else to_step_count(fill.quantity)))


def _booked_steps(member: Booking, held_units: int) -> StepCount:
    units = abs(held_units) if member.units is None else member.units
    return units * STEPS_PER_UNIT


def _member_listings(order: tuple[Booked, ...]) -> list[tuple[Booked, ...]]:
    return list(product(*(booked.listings() for booked in order)))


def _named(
    labels: tuple[str, ...] | None, booked: Mapping[str, BaseExchangeAction]
) -> tuple[BaseExchangeAction, ...] | None:
    if labels is None:
        return None
    unbooked = [label for label in labels if label not in booked]
    if unbooked:
        raise AssertionError(
            f"the booking waits on {unbooked}, which no booking ahead of it "
            "carries; a batch member's label is not booked"
        )
    return tuple(booked[label] for label in labels)


def _opening(builder: FuturesOrderBuilder) -> FuturesOrderBuilder:
    return builder.params(BOOKING_VENUE, **{BOOKING_FIELD: OPENING})


def _order_of(builder: Builder) -> FuturesOrderBuilder:
    if not isinstance(builder, FuturesOrderBuilder):
        raise AssertionError("a batch holds orders, never a close of the position")
    return builder


def _far_limit_entry(account: FuturesAccount, units: int) -> FuturesOrderBuilder:
    return account.long_entry(BTC, units * UNIT).limit(PRICE * _FAR_BELOW)


def _resting_entry(
    units: int, account: FuturesAccount, _: TrackedPosition | None
) -> FuturesOrderBuilder:
    return _far_limit_entry(account, units)


def _opening_entry(
    account: FuturesAccount, symbol: Symbol, units: int
) -> FuturesOrderBuilder:
    entry = account.long_entry if units > 0 else account.short_entry
    return entry(symbol, abs(units) * UNIT)


def _close_position(
    closing_ratio: float, account: FuturesAccount, _: TrackedPosition | None
) -> FuturesCloseBuilder:
    return account.close_position(BTC, closing_ratio)


def _close_tracked(
    account: FuturesAccount, tracked: TrackedPosition | None
) -> FuturesOrderBuilder:
    if tracked is None:
        raise AssertionError("the scenario closes a profile that holds nothing")
    return account.close_tracked_position(BTC, tracked)


def _exit(
    symbol: Symbol,
    quantity: float,
    reduce_only: bool,
    protections: tuple[float | None, float | None],
    account: FuturesAccount,
    tracked: TrackedPosition | None,
) -> FuturesOrderBuilder:
    if tracked is None:
        raise AssertionError("the scenario exits a profile that holds nothing")
    exit_order = (
        account.long_exit if tracked.side is PositionSide.LONG else account.short_exit
    )
    builder = exit_order(symbol, quantity, reduce_only=reduce_only)
    stop_loss, take_profit = protections
    if stop_loss is not None:
        builder = builder.stop_loss(stop_loss)
    if take_profit is not None:
        builder = builder.take_profit(take_profit)
    return builder


def _resting_exit(
    closes: PositionSide,
    quantity: float,
    kind: OrderKind,
    reduce_only: bool,
    price: float,
    account: FuturesAccount,
    _: TrackedPosition | None,
) -> FuturesOrderBuilder:
    exit_order = (
        account.long_exit if closes is PositionSide.LONG else account.short_exit
    )
    builder = exit_order(BTC, quantity, reduce_only=reduce_only)
    if kind is OrderKind.TRIGGER:
        return builder.trigger(price)
    return builder.limit(price)


def _market_entry(
    symbol: Symbol,
    side: OrderSide,
    quantity: float,
    account: FuturesAccount,
    _: TrackedPosition | None,
) -> FuturesOrderBuilder:
    entry = account.long_entry if side is BUY else account.short_entry
    return entry(symbol, quantity)


def _closure(
    labels: Sequence[str], labelled: Mapping[str, int], waited_on: Sequence[set[int]]
) -> set[int]:
    return set().union(
        *({labelled[label]} | waited_on[labelled[label]] for label in labels)
    )


def _dataclass_text(instance: object) -> str:
    return _call_text(
        type(instance).__name__,
        [
            f"{each.name}={_source(getattr(instance, each.name))}"
            for each in fields(instance)
            if each.init and not _is_default(each, getattr(instance, each.name))
        ],
    )


def _given(**options: object) -> tuple[tuple[str, object], ...]:
    return tuple((name, value) for name, value in options.items() if value is not None)


def _call_text(name: str, arguments: Iterable[str]) -> str:
    return f"{name}({', '.join(arguments)})"


def _source(value: object) -> str:
    if isinstance(value, Booking):
        return repr(value)
    if isinstance(value, str) and value in _TAG_NAMES:
        return _TAG_NAMES[value]
    if isinstance(value, OrderSide):
        return value.name
    if isinstance(value, Symbol):
        return "ETH" if value == ETH else "BTC"
    if isinstance(value, Enum):
        return f"{type(value).__name__}.{value.name}"
    if isinstance(value, Mapping):
        return _mapping_text(value)
    if isinstance(value, tuple):
        return _tuple_text([_source(item) for item in value])
    if is_dataclass(value) and not isinstance(value, type):
        return _dataclass_text(value)
    return repr(value)


def _is_default(each: Field[object], value: object) -> bool:
    if each.default is not MISSING:
        return value == each.default
    if each.default_factory is not MISSING:
        return value == each.default_factory()
    return False


def _mapping_text(mapping: Mapping[object, object]) -> str:
    items = ", ".join(
        f"{_source(key)}: {_source(item)}" for key, item in mapping.items()
    )
    return f"{{{items}}}"


def _tuple_text(items: Sequence[str]) -> str:
    return f"({items[0]},)" if len(items) == 1 else f"({', '.join(items)})"
