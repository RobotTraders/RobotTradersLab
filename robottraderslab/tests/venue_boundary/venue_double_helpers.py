import asyncio
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from functools import partial
from typing import Any, Protocol, override

from robottraderslab import Symbol
from robottraderslab.backtester.simulator import (
    CacheFillRecorder,
    FeeRates,
    FuturesSimulationEngine,
    OHLCVsBySymbol,
    SimulatedFuturesExchange,
    fee_model_for,
)
from robottraderslab.exceptions import (
    ExchangeRecoverableError,
    ExchangeTransientError,
    InsufficientMarginError,
)
from robottraderslab.exchanges import (
    NO_VENUE_PARAMS,
    Execution,
    Instrument,
    OrderRequest,
    OrderSide,
    OrderType,
    PlacedOrder,
    PositionSnapshot,
    StopLoss,
    TakeProfit,
    TimeInForce,
    TriggerType,
    VenueFill,
    VenueParams,
)
from robottraderslab.strategies import (
    profile_tag,
    tag_of,
)
from robottraderslab_core.engine import (
    StepCount,
    position_steps,
    to_quantity,
    to_step_count,
)
from robottraderslab_core.exchanges import PlacementReserve
from robottraderslab_core.ohlcv import OHLCVRow

BTC = Symbol.create("BTC/USDT:USDT")
ETH = Symbol.create("ETH/USDT:USDT")
SYMBOLS = (BTC, ETH)
UNREPORTED = profile_tag("1d", "old")
BOOKING_VENUE = "strict venue"
BOOKING_FIELD = "booking"
PRICE = 100.0
SELL = OrderSide.SELL
BUY = OrderSide.BUY
ROUND_TRIP_SECONDS = 0.001
FIRST_OPEN = datetime(2024, 1, 1, tzinfo=UTC)
CANDLE_LENGTH = timedelta(days=1)
INITIAL_BALANCE = 10_000.0
NO_POSITION_REFUSAL = "22002 No position to close"
ABOVE_POSITION_REFUSAL = (
    "40804 The number of closed positions cannot exceed the number of positions held"
)
MARGIN_REFUSAL = "40762 The order amount exceeds the balance"
TRANSIENT_ANSWER = "the venue timed out after accepting the order"
POSITION_READ_REFUSAL = "the venue could not be reached for the positions"
NO_ORDER_ANSWER = (
    "the venue answered the order with no order id and holds no order under "
    "its client order id, so it counts as not placed"
)
_BATCH_CALL: ContextVar[int | None] = ContextVar("_BATCH_CALL", default=None)


class Answer(StrEnum):
    FILLS = "fills"
    REFUSED = "is refused for margin"
    GIVES_UP = "fills, then times out on its first attempt"
    READS_NO_FILL = "fills but its fill cannot be read"
    LANDS_LATE = "times out on every attempt and fills once the next read of the positions is answered"
    NEVER_LANDS = "times out on every attempt and never fills"


class OrderKind(StrEnum):
    MARKET = "market"
    LIMIT = "limit"
    TRIGGER = "trigger"
    CANCEL = "cancel"
    POSITION_STOP_LOSS = "position stop-loss"
    POSITION_TAKE_PROFIT = "position take-profit"


class Judging(StrEnum):
    IN_ARRIVAL_ORDER = "in arrival order"
    IN_REVERSE = "in reverse arrival order"


class RefusalReason(StrEnum):
    POSITION = "exceeds the position it closes"
    MARGIN = "needs margin the account does not have"
    LOCKED = "meets resting reduce-only orders that another order in flight freed"


@dataclass(frozen=True)
class FillsPart:
    """The answer of a market order the venue fills for part of its quantity.

    The venue places and reports only `quantity`, as it does when the book
    holds less than the order asks and the rest is cancelled.

    Attributes:
        readable: Whether a read of the order's fill answers; when not, the
            engine knows only that the order was accepted.
    """

    quantity: float
    readable: bool = True


@dataclass(frozen=True)
class Arrival:
    """An order or a cancel as the venue received it and, once judged, as it was judged.

    A cancel carries the side, the size, the reduce-only flag, the tag and
    the booking of the order it cancels; a position's stop-loss or
    take-profit carries the side that closes the position and the size the
    venue held when it arrived.

    Attributes:
        call: The number of the call it came in; the members of one batch
            share it.
        held_steps: The venue's signed position on the symbol when the order
            arrived.
        judged_as: Its rank among the orders the venue judged, from 1; None
            until the venue judges it.
        judged_held_steps: The venue's signed position on the symbol when it
            judged the order; None until then.
        resend: Whether it came under a client order id the venue had already
            accepted, so that it placed nothing and moved nothing.
        booking: The name of the booking the order came from, carried in
            its venue fields; None for an order that names none, a stop-loss
            or take-profit set on the position among them.
        price: The price a resting order rests at, a limit's limit price and
            a trigger's trigger price; None for an order at market and a
            cancel.
        stop_loss: The trigger price of the stop-loss the order carries; None
            when it carries none.
        take_profit: The trigger price of the take-profit the order carries;
            None when it carries none.
    """

    symbol: Symbol
    side: OrderSide
    steps: StepCount
    reduce_only: bool
    kind: OrderKind
    tag: str | None
    call: int
    held_steps: StepCount
    judged_as: int | None = None
    judged_held_steps: StepCount | None = None
    resend: bool = False
    booking: str | None = None
    price: float | None = None
    stop_loss: float | None = None
    take_profit: float | None = None


@dataclass(frozen=True)
class CandleFill:
    """A fill the venue made of an order resting on it while it played a candle.

    Attributes:
        steps: What filled, in steps.
        booking: The name of the booking the order came from, as its
            arrival named it; None for an order that named none.
    """

    symbol: Symbol
    side: OrderSide
    steps: StepCount
    tag: str | None
    booking: str | None


@dataclass(frozen=True)
class ReleasedOrder:
    """A resting reduce-only limit the venue cancelled to place a reduce-only order the position held back under the lock.

    Attributes:
        steps: The order's size, in steps.
        booking: The name of the booking the order came from, as its arrival
            named it; None for an order that named none.
    """

    symbol: Symbol
    side: OrderSide
    steps: StepCount
    tag: str | None
    booking: str | None


@dataclass(frozen=True)
class Refusal:
    """An order the venue refused, why, and the text it answered with."""

    arrival: Arrival
    reason: RefusalReason
    answer: str


@dataclass(frozen=True)
class VenueOptions:
    """How the venue answers the cycle under test.

    Attributes:
        answers: The answer to each market order of a tag; a tag named nowhere
            fills.
        no_free_margin: Whether every order that is not reduce-only is refused
            for margin.
        judging: The order the venue judges the orders in flight together in.
        position_gone_before_first_order: Whether the venue closes the
            position it holds on a symbol, outside the engine, as a stop fired
            at the venue would, right before the first order or cancel of the
            cycle reaches it; a flat symbol is left as it is.
        positions_unreadable: Whether every read of the positions fails, as
            a venue that cannot be reached answers it.
        position_reads_time_out: Whether every read of the positions times
            out, an answer the engine retries.
        locks_position: Whether the venue holds the position back under its
            resting reduce-only limit orders, as both Bitget accounts do: a
            reduce-only market or limit order larger than what they leave is
            placed once the venue has cancelled the oldest of them, one after
            another, until it fits, and of
            reduce-only market orders in flight together that each need one
            cancelled, the first judged is placed and each later one becomes
            no order.
    """

    answers: Mapping[str, Answer | FillsPart] = field(default_factory=dict)
    no_free_margin: bool = False
    judging: Judging = Judging.IN_ARRIVAL_ORDER
    position_gone_before_first_order: bool = False
    positions_unreadable: bool = False
    position_reads_time_out: bool = False
    locks_position: bool = False


@dataclass(frozen=True)
class OutsideClose:
    """A position the venue closed outside the engine, with an order no profile's tag carries.

    Attributes:
        symbol: The symbol whose position it closed.
        steps: The venue's signed position on the symbol when it closed it.
    """

    symbol: Symbol
    steps: StepCount


class _RestingOrder(Protocol):
    """An order resting on the simulator, read for the cancel that names it."""

    order_id: str
    side: OrderSide
    quantity: float
    reduce_only: bool
    client_order_id: str | None


@dataclass
class _InFlight:
    """An arrival not answered yet, waiting for its turn to be judged.

    Attributes:
        turn: Set when the arrivals judged ahead of it in its group are judged.
        following: The arrival of its group judged right after it, if any.
    """

    turn: asyncio.Event = field(default_factory=asyncio.Event)
    following: "_InFlight | None" = None


class CandleFillsEngine(FuturesSimulationEngine):
    """The simulator, keeping the fills of each candle it plays, which are the fills of the orders resting on it."""

    def __init__(self) -> None:
        fill_recorder = CacheFillRecorder()
        super().__init__(
            initial_balance={"USDT": INITIAL_BALANCE},
            fee_rates=FeeRates(maker=0.0, taker=0.0),
            margin_currency="USDT",
            fee_model=fee_model_for("cost", PlacementReserve()),
            fill_recorder=fill_recorder,
        )
        self.fill_recorder = fill_recorder
        self.candle_fills: list[VenueFill] = []

    @override
    def simulate_on_current_ohlcvs(
        self, timestamp_arg: datetime, ohlcvs: OHLCVsBySymbol
    ) -> None:
        """Play the candles as the simulator does, and keep the fills they made."""
        super().simulate_on_current_ohlcvs(timestamp_arg, ohlcvs)
        self.candle_fills.extend(self.get_last_fills().values())


class StrictVenue(SimulatedFuturesExchange):
    """A simulated one-way venue that refuses what Bitget refuses and records what reaches it.

    Each order is recorded as it arrives and judged one round trip later; one
    sent again under a client order id the venue accepted is answered with
    the order first placed and moves nothing, as a connector owes.
    Orders that each arrived before any of them was judged are in flight
    together, and the venue judges them as a group, in arrival order or in
    reverse as its options say, since requests sent together reach a venue
    in no order the sender controls. A reduce-only market or limit order is
    refused as Bitget classic refuses it at placement
    (`raw/probes/2026-11-24_bitget-classic-reduce-only.md`; for a limit,
    `raw/probes/2026-12-03_bitget-resting-reduce-only-orders.md`, A and B):
    with `22002` on a flat symbol or on the side of the position, with
    `40804` above the position, where the simulator alone would cut it down
    to the position; a reduce-only trigger is placed unjudged, as Bitget
    classic places it on a flat symbol and both accounts above the position
    (the same record, A and B), the unified connector alone refusing one on
    a flat symbol. Under the option that locks the position, a reduce-only
    market or limit order larger than what the resting reduce-only limits
    leave is placed once the venue has cancelled the oldest of them, one
    after another, until it fits, as both
    Bitget accounts do (`raw/probes/2026-12-02_reduce-only-answers-bitget.md`,
    B4, for a market order; `raw/probes/2026-12-03_bitget-resting-reduce-only-orders.md`,
    C, for a limit, each measured with orders of one step), a resting
    reduce-only trigger holding nothing back (the same record, C); of two
    reduce-only market orders sent together that each meet the lock, one is
    placed and the other becomes no order (B4, and
    `raw/probes/2026-12-03_bitget-answer-without-order-id.md`), which the
    connector reports as not placed. A refusal for margin answers `40762`
    (`raw/probes/2026-11-30_bitget-stacked-exits-ahead-of-entry.md`). It also
    answers a tag's market orders as the scenario scripts them and, without
    free margin, refuses every order that is not reduce-only; everything else
    is the simulator's own behaviour. A cancel of an order resting on the
    venue, by its id or with every order of its symbol, and a stop-loss or
    take-profit set on the position arrive, are judged and are recorded as
    an order is, and a cancel by an id naming no resting order goes to the
    simulator unrecorded; a position its options take off the venue is
    recorded among its outside closes, never as an arrival. Each order's
    arrival names the booking it came from as the order states it in its
    venue fields, which reach the venue from a single order and from a batch
    alike, a cancel's the booking of the order it cancels; a stop-loss or
    take-profit set on the position names none. It counts the reads of the positions and the reads of each
    order's fill, and leaves out of every read of the executions the fills
    of the orders tagged `UNREPORTED`, as a venue leaves out a fill older
    than any window it serves; it trades every symbol under the minimum
    order value it is given.
    """

    def __init__(
        self, simulation_engine: CandleFillsEngine, minimum_order_value: float | None
    ) -> None:
        super().__init__(simulation_engine, simulation_engine.fill_recorder)
        self._engine = simulation_engine
        self._minimum_order_value = minimum_order_value
        self.position_reads = 0
        self.fill_reads: Counter[str] = Counter()
        self.arrivals: list[Arrival] = []
        self.refusals: list[Refusal] = []
        self.outside_closes: list[OutsideClose] = []
        self.released: list[ReleasedOrder] = []
        self._options = VenueOptions()
        self._calls = 0
        self._judged = 0
        self._in_flight: list[_InFlight] = []
        self._accepted: dict[str, PlacedOrder] = {}
        self._bookings: dict[str | None, str] = {}
        self._group = 0
        self._groups: dict[int, int] = {}
        self._groups_released: set[int] = set()
        self._outside_close_due = False
        self._landing_late: dict[str | None, Callable[[], Awaitable[PlacedOrder]]] = {}
        self._never_landing: set[str | None] = set()

    @override
    async def place_limit_order(
        self,
        symbol: Symbol,
        side: OrderSide,
        quantity: float,
        price: float,
        reduce_only: bool = False,
        stop_loss: StopLoss | None = None,
        take_profit: TakeProfit | None = None,
        trigger_price: float | None = None,
        client_order_id: str | None = None,
        time_in_force: TimeInForce = TimeInForce.GTC,
        params: VenueParams = NO_VENUE_PARAMS,
        trigger_type: TriggerType = TriggerType.DEFAULT,
        reason: str | None = None,
        extra_fields: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> PlacedOrder:
        await self._close_outside_once(symbol)
        kind = OrderKind.LIMIT if trigger_price is None else OrderKind.TRIGGER
        arrival = self._arrival(
            symbol, side, quantity, reduce_only, kind, client_order_id
        )
        place = partial(
            super().place_limit_order,
            symbol,
            side,
            quantity,
            price,
            reduce_only,
            stop_loss,
            take_profit,
            trigger_price,
            client_order_id,
            time_in_force,
            params,
            trigger_type,
            reason,
            extra_fields,
            **kwargs,
        )
        return await self._send(
            _carrying(
                arrival,
                params,
                (stop_loss, take_profit),
                price if trigger_price is None else trigger_price,
            ),
            place,
            Answer.FILLS,
            client_order_id,
        )

    @override
    async def place_market_order(
        self,
        symbol: Symbol,
        side: OrderSide,
        quantity: float,
        reduce_only: bool = False,
        stop_loss: StopLoss | None = None,
        take_profit: TakeProfit | None = None,
        trigger_price: float | None = None,
        client_order_id: str | None = None,
        params: VenueParams = NO_VENUE_PARAMS,
        trigger_type: TriggerType = TriggerType.DEFAULT,
        reason: str | None = None,
        extra_fields: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> PlacedOrder:
        await self._close_outside_once(symbol)
        kind = OrderKind.MARKET if trigger_price is None else OrderKind.TRIGGER
        arrival = _carrying(
            self._arrival(symbol, side, quantity, reduce_only, kind, client_order_id),
            params,
            (stop_loss, take_profit),
            trigger_price,
        )
        answer = self._answer_to(arrival)
        place = partial(
            super().place_market_order,
            symbol,
            side,
            _placed_quantity(quantity, answer),
            reduce_only,
            stop_loss,
            take_profit,
            trigger_price,
            client_order_id,
            params,
            trigger_type,
            reason,
            extra_fields,
            **kwargs,
        )
        return await self._send(arrival, place, answer, client_order_id)

    @override
    async def cancel_order_by_id(self, symbol: Symbol, order_id: str) -> None:
        """Record a cancel of a resting order with the order it cancels, and judge it in its turn as an order is judged.

        A cancel naming no resting order goes to the simulator unrecorded.
        """
        await self._close_outside_once(symbol)
        resting = next(
            (
                order
                for order in self.simulation_engine.open_orders
                if order.order_id == order_id
            ),
            None,
        )
        if resting is None:
            await super().cancel_order_by_id(symbol, order_id)
            return
        await self._cancel_resting(symbol, resting)

    @override
    async def cancel_orders_for_symbol(self, symbol: Symbol) -> None:
        """Record a cancel of each order resting on the symbol, all in one call, each judged in its turn as an order is judged."""
        await self._close_outside_once(symbol)
        resting = [
            order
            for order in self.simulation_engine.open_orders
            if order.symbol == symbol
        ]
        token = _BATCH_CALL.set(self._next_call())
        try:
            await asyncio.gather(
                *(self._cancel_resting(symbol, order) for order in resting)
            )
        finally:
            _BATCH_CALL.reset(token)

    @override
    async def get_executions_since(
        self, since: datetime, symbols: Iterable[Symbol]
    ) -> list[Execution]:
        """Every fill the run recorded but the fills of the orders tagged `UNREPORTED`."""
        return [
            execution
            for execution in await super().get_executions_since(since, symbols)
            if tag_of(execution.client_order_id) != UNREPORTED
        ]

    @override
    async def get_instrument(self, symbol: Symbol) -> Instrument:
        """The simulator's trading rules, under the minimum order value the venue was given."""
        return replace(
            await super().get_instrument(symbol),
            minimum_order_value=self._minimum_order_value,
        )

    @override
    async def get_open_positions(
        self, symbols: Iterable[Symbol], *, with_protections: bool = False
    ) -> dict[Symbol, PositionSnapshot]:
        """Count the read, and fail it when the options make the positions unreadable; once it is answered, fill the orders answered `Answer.LANDS_LATE`."""
        self.position_reads += 1
        if self._options.positions_unreadable:
            raise ExchangeRecoverableError(POSITION_READ_REFUSAL)
        if self._options.position_reads_time_out:
            raise ExchangeTransientError(TRANSIENT_ANSWER)
        positions = await super().get_open_positions(
            symbols, with_protections=with_protections
        )
        await self._land_late()
        return positions

    @override
    async def update_position_stop_loss(
        self,
        symbol: Symbol,
        trigger_price: float,
        trigger_type: TriggerType = TriggerType.DEFAULT,
        client_order_id: str | None = None,
    ) -> PlacedOrder:
        """Record the stop-loss with the position it closes, and judge it in its turn as an order is judged."""
        await self._close_outside_once(symbol)
        arrival = replace(
            self._protection(symbol, OrderKind.POSITION_STOP_LOSS, client_order_id),
            stop_loss=trigger_price,
        )
        return await self._judged_in_turn(
            arrival,
            partial(
                self._pass_on,
                partial(
                    super().update_position_stop_loss,
                    symbol,
                    trigger_price,
                    trigger_type,
                    client_order_id,
                ),
            ),
        )

    @override
    async def update_position_take_profit(
        self,
        symbol: Symbol,
        trigger_price: float,
        trigger_type: TriggerType = TriggerType.DEFAULT,
        client_order_id: str | None = None,
    ) -> PlacedOrder:
        """Record the take-profit with the position it closes, and judge it in its turn as an order is judged."""
        await self._close_outside_once(symbol)
        arrival = replace(
            self._protection(symbol, OrderKind.POSITION_TAKE_PROFIT, client_order_id),
            take_profit=trigger_price,
        )
        return await self._judged_in_turn(
            arrival,
            partial(
                self._pass_on,
                partial(
                    super().update_position_take_profit,
                    symbol,
                    trigger_price,
                    trigger_type,
                    client_order_id,
                ),
            ),
        )

    @override
    async def place_orders(
        self, requests: Sequence[OrderRequest]
    ) -> list[PlacedOrder | None]:
        """Number the call once, so that every member of it shares the number.

        The simulator places the members one after another, each judged one
        round trip after it arrives, so they reach the venue one round trip
        apart, as from a connector sending a batch in more than one request:
        an order of another booking in flight may arrive between two of them.
        """
        token = _BATCH_CALL.set(self._next_call())
        try:
            return await super().place_orders(requests)
        finally:
            _BATCH_CALL.reset(token)

    def candle_fills(self) -> list[CandleFill]:
        """The fills, in steps, the venue made of resting orders while it played the candles that followed the last `watch`, in the order made.

        A fill is named by the client order id its execution carries, which a
        fired trigger's order keeps.
        """
        client_order_ids = {
            execution.order_id: execution.client_order_id
            for execution in self.simulation_engine.get_executions_since(FIRST_OPEN)
        }
        return [
            CandleFill(
                symbol=fill.symbol,
                side=fill.side,
                steps=to_step_count(fill.quantity),
                tag=tag_of(client_order_ids.get(fill.order_id)),
                booking=self._bookings.get(client_order_ids.get(fill.order_id)),
            )
            for fill in self._engine.candle_fills
        ]

    def watch(self, options: VenueOptions) -> None:
        """Answer as `options` say from now on, and record afresh what arrives and what fills from now on.

        The calls and the judgements are numbered afresh too, from 1.
        """
        self._options = options
        self._outside_close_due = options.position_gone_before_first_order
        self.arrivals.clear()
        self.refusals.clear()
        self.outside_closes.clear()
        self.released.clear()
        self.position_reads = 0
        self.fill_reads.clear()
        self._engine.candle_fills.clear()
        self._calls = 0
        self._judged = 0

    def _answer_to(self, arrival: Arrival) -> Answer | FillsPart:
        if arrival.kind is not OrderKind.MARKET or arrival.tag is None:
            return Answer.FILLS
        return self._options.answers.get(arrival.tag, Answer.FILLS)

    def _arrival(
        self,
        symbol: Symbol,
        side: OrderSide,
        quantity: float,
        reduce_only: bool,
        kind: OrderKind,
        client_order_id: str | None,
    ) -> Arrival:
        return Arrival(
            symbol=symbol,
            side=side,
            steps=to_step_count(quantity),
            reduce_only=reduce_only,
            kind=kind,
            tag=tag_of(client_order_id),
            call=_BATCH_CALL.get() or self._next_call(),
            held_steps=self._held_steps(symbol),
            booking=self._bookings.get(client_order_id),
        )

    def _protection(
        self, symbol: Symbol, kind: OrderKind, client_order_id: str | None
    ) -> Arrival:
        held_steps = self._held_steps(symbol)
        return self._arrival(
            symbol,
            SELL if held_steps > 0 else BUY,
            to_quantity(abs(held_steps)),
            True,
            kind,
            client_order_id,
        )

    def _next_call(self) -> int:
        self._calls += 1
        return self._calls

    async def _close_outside_once(self, symbol: Symbol) -> None:
        if not self._outside_close_due:
            return
        self._outside_close_due = False
        held_steps = self._held_steps(symbol)
        if held_steps == 0:
            return
        self.outside_closes.append(OutsideClose(symbol=symbol, steps=held_steps))
        await super().place_market_order(
            symbol,
            SELL if held_steps > 0 else BUY,
            to_quantity(abs(held_steps)),
            reduce_only=True,
        )

    async def _send(
        self,
        arrival: Arrival,
        place: Callable[[], Awaitable[PlacedOrder]],
        answer: Answer | FillsPart,
        client_order_id: str | None,
    ) -> PlacedOrder:
        if client_order_id is not None and arrival.booking is not None:
            self._bookings[client_order_id] = arrival.booking
        if client_order_id in self._landing_late or (
            client_order_id is not None and client_order_id in self._never_landing
        ):
            self.arrivals.append(replace(arrival, resend=True))
            await asyncio.sleep(ROUND_TRIP_SECONDS)
            raise ExchangeTransientError(TRANSIENT_ANSWER)
        if client_order_id in self._accepted:
            self.arrivals.append(replace(arrival, resend=True))
            await asyncio.sleep(ROUND_TRIP_SECONDS)
            return self._accepted[client_order_id]
        return await self._judged_in_turn(
            arrival,
            partial(
                self._judge, place=place, answer=answer, client_order_id=client_order_id
            ),
        )

    async def _judged_in_turn[T](
        self, arrival: Arrival, judge: Callable[[int], Awaitable[T]]
    ) -> T:
        in_flight = _InFlight()
        index = len(self.arrivals)
        self.arrivals.append(arrival)
        self._groups[index] = self._group
        group = self._in_flight
        group.append(in_flight)
        await asyncio.sleep(ROUND_TRIP_SECONDS)
        if group is self._in_flight:
            self._in_flight = []
            self._group += 1
            self._line_up(group)
        await in_flight.turn.wait()
        try:
            return await judge(index)
        finally:
            if in_flight.following is not None:
                in_flight.following.turn.set()

    def _line_up(self, group: list[_InFlight]) -> None:
        ordered = group[::-1] if self._options.judging is Judging.IN_REVERSE else group
        for ahead, behind in zip(ordered, ordered[1:]):
            ahead.following = behind
        ordered[0].turn.set()

    async def _judge(
        self,
        index: int,
        place: Callable[[], Awaitable[PlacedOrder]],
        answer: Answer | FillsPart,
        client_order_id: str | None,
    ) -> PlacedOrder:
        arrival = self._mark_judged(index)
        self._refuse_what_bitget_refuses(arrival)
        if answer is Answer.REFUSED:
            raise self._refuse(
                arrival, RefusalReason.MARGIN, InsufficientMarginError(MARGIN_REFUSAL)
            )
        if self._options.locks_position and _held_back_by_the_lock(arrival):
            await self._release_the_lock(arrival, index)
        if answer is Answer.LANDS_LATE:
            self._landing_late[client_order_id] = place
            raise ExchangeTransientError(TRANSIENT_ANSWER)
        if answer is Answer.NEVER_LANDS:
            self._never_landing.add(client_order_id)
            raise ExchangeTransientError(TRANSIENT_ANSWER)
        placed = await place()
        unreadable = answer is Answer.READS_NO_FILL or (
            isinstance(answer, FillsPart) and not answer.readable
        )
        get_fill = _no_fill if unreadable else placed.get_fill
        placed = PlacedOrder(
            order_id=placed.order_id,
            get_fill=partial(self._read_fill, placed.order_id, get_fill),
        )
        if client_order_id is not None:
            self._accepted[client_order_id] = placed
        if answer is Answer.GIVES_UP:
            raise ExchangeTransientError(TRANSIENT_ANSWER)
        return placed

    async def _land_late(self) -> None:
        landing = list(self._landing_late.items())
        self._landing_late.clear()
        for client_order_id, place in landing:
            placed = await place()
            if client_order_id is not None:
                self._accepted[client_order_id] = placed

    async def _read_fill(
        self, order_id: str, get_fill: Callable[[], Awaitable[VenueFill | None]]
    ) -> VenueFill | None:
        self.fill_reads[order_id] += 1
        return await get_fill()

    async def _cancel_resting(self, symbol: Symbol, resting: _RestingOrder) -> None:
        arrival = self._arrival(
            symbol,
            resting.side,
            resting.quantity,
            resting.reduce_only,
            OrderKind.CANCEL,
            resting.client_order_id,
        )
        await self._judged_in_turn(
            arrival,
            partial(
                self._pass_on,
                partial(super().cancel_order_by_id, symbol, resting.order_id),
            ),
        )

    async def _pass_on[T](self, operation: Callable[[], Awaitable[T]], index: int) -> T:
        self._mark_judged(index)
        return await operation()

    def _mark_judged(self, index: int) -> Arrival:
        self._judged += 1
        arrival = replace(
            self.arrivals[index],
            judged_as=self._judged,
            judged_held_steps=self._held_steps(self.arrivals[index].symbol),
        )
        self.arrivals[index] = arrival
        return arrival

    def _held_steps(self, symbol: Symbol) -> StepCount:
        return position_steps(self.simulation_engine.open_positions.get(symbol))

    def _refuse_what_bitget_refuses(self, arrival: Arrival) -> None:
        if not arrival.reduce_only:
            self._refuse_without_free_margin(arrival)
            return
        if arrival.kind is OrderKind.TRIGGER:
            return
        closable = closable_steps(arrival.side, self._held_steps(arrival.symbol))
        if closable == 0:
            raise self._refuse(
                arrival,
                RefusalReason.POSITION,
                ExchangeRecoverableError(NO_POSITION_REFUSAL),
            )
        if arrival.steps > closable:
            raise self._refuse(
                arrival,
                RefusalReason.POSITION,
                ExchangeRecoverableError(ABOVE_POSITION_REFUSAL),
            )

    def _refuse_without_free_margin(self, arrival: Arrival) -> None:
        if self._options.no_free_margin:
            raise self._refuse(
                arrival, RefusalReason.MARGIN, InsufficientMarginError(MARGIN_REFUSAL)
            )

    async def _release_the_lock(self, arrival: Arrival, index: int) -> None:
        """Cancel the oldest resting reduce-only limits on the arrival's side until it fits beside the others, unless a market order of its group already freed one, which drops it.

        The order dropped follows the classic account, where it cancels
        nothing; on the unified account a dropped order still cancelled a
        resting limit in one run
        (`raw/probes/2026-12-03_bitget-answer-without-order-id.md`). Each
        order measured was one step, freeing one limit: cancelling several
        limits until a larger order fits is not measured.
        """
        held_back = [
            order
            for order in self.simulation_engine.open_orders
            if order.symbol == arrival.symbol
            and order.side is arrival.side
            and order.reduce_only
            and order.kind is OrderType.LIMIT
        ]
        room = closable_steps(arrival.side, self._held_steps(arrival.symbol)) - sum(
            to_step_count(order.quantity) for order in held_back
        )
        if arrival.steps <= room:
            return
        group = self._groups[index]
        if arrival.kind is OrderKind.MARKET and group in self._groups_released:
            raise self._refuse(
                arrival, RefusalReason.LOCKED, ExchangeRecoverableError(NO_ORDER_ANSWER)
            )
        if arrival.kind is OrderKind.MARKET:
            self._groups_released.add(group)
        while arrival.steps > room:
            oldest = held_back.pop(0)
            room += to_step_count(oldest.quantity)
            self.released.append(
                ReleasedOrder(
                    symbol=oldest.symbol,
                    side=oldest.side,
                    steps=to_step_count(oldest.quantity),
                    tag=tag_of(oldest.client_order_id),
                    booking=self._bookings.get(oldest.client_order_id),
                )
            )
            await super().cancel_order_by_id(oldest.symbol, oldest.order_id)

    def _refuse(
        self,
        arrival: Arrival,
        reason: RefusalReason,
        refusal: ExchangeRecoverableError,
    ) -> ExchangeRecoverableError:
        self.refusals.append(
            Refusal(arrival=arrival, reason=reason, answer=str(refusal))
        )
        return refusal


def new_strict_venue(minimum_order_value: float | None = None) -> StrictVenue:
    """Return a strict venue holding USDT, charging no fee, recording executions and trading under `minimum_order_value`, none by default."""
    venue = StrictVenue(CandleFillsEngine(), minimum_order_value)
    venue.simulation_engine.enable_execution_recording()
    return venue


def play_candle(venue: StrictVenue, candle: int, price: float = PRICE) -> None:
    """Let the venue play one candle of each symbol, numbered from the first, trading flat at `price`."""
    opened_at = FIRST_OPEN + candle * CANDLE_LENGTH
    venue.simulation_engine.simulate_on_current_ohlcvs(
        opened_at,
        {
            symbol: OHLCVRow(
                timestamp=opened_at,
                open=price,
                high=price,
                low=price,
                close=price,
                volume=1000.0,
            )
            for symbol in SYMBOLS
        },
    )


def closable_steps(side: OrderSide, held_steps: StepCount) -> StepCount:
    return max(held_steps if side is SELL else -held_steps, 0)


def _held_back_by_the_lock(arrival: Arrival) -> bool:
    return arrival.reduce_only and arrival.kind in (OrderKind.MARKET, OrderKind.LIMIT)


def _carrying(
    arrival: Arrival,
    params: VenueParams,
    protections: tuple[StopLoss | None, TakeProfit | None],
    price: float | None,
) -> Arrival:
    stop_loss, take_profit = protections
    return replace(
        arrival,
        booking=params.get(BOOKING_VENUE, {}).get(BOOKING_FIELD),
        price=price,
        stop_loss=None if stop_loss is None else stop_loss.trigger_price,
        take_profit=None if take_profit is None else take_profit.trigger_price,
    )


def _placed_quantity(quantity: float, answer: Answer | FillsPart) -> float:
    if isinstance(answer, FillsPart):
        return min(answer.quantity, quantity)
    return quantity


async def _no_fill() -> VenueFill | None:
    return None
