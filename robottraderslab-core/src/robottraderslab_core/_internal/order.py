import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Literal, Protocol

from .exceptions import BotCriticalError
from .price import validate_price
from .symbol import Symbol

logger = logging.getLogger(__name__)


class OrderType(StrEnum):
    """The kind of an order, read off an open order or a fill.

    A `TRIGGER` order waits for price to reach a level, then goes at market or
    at its limit. A `STOP_LOSS` or a `TAKE_PROFIT` protects a position and
    closes it when its level is reached. A `TRAILING_STOP` closes a position
    when the price retraces from its best point by a distance the venue holds
    fixed. A `LIQUIDATION` is the venue closing a position whose margin ran
    out; no strategy places one.
    """

    LIMIT = "limit"
    MARKET = "market"
    TRIGGER = "trigger"
    STOP_LOSS = "stop-loss"
    TAKE_PROFIT = "take-profit"
    TRAILING_STOP = "trailing-stop"
    LIQUIDATION = "liquidation"


type ProtectionKind = Literal[
    OrderType.STOP_LOSS, OrderType.TAKE_PROFIT, OrderType.TRAILING_STOP
]

type FillEffect = Literal["open", "increase", "reduce", "close"]
"""What a fill did to the position on its symbol."""

type FillSource = Literal["strategy", "take-profit", "stop-loss", "liquidation"]
"""What produced a fill: an order the strategy placed, an entry included, or
a protection or a liquidation the venue fired.
"""

VENUE_FIRED_SOURCES: dict[OrderType, FillSource] = {
    OrderType.STOP_LOSS: "stop-loss",
    OrderType.TAKE_PROFIT: "take-profit",
    OrderType.LIQUIDATION: "liquidation",
}

RESTING_ENTRY_KINDS: frozenset[OrderType] = frozenset(
    {OrderType.LIMIT, OrderType.TRIGGER}
)

PROTECTION_KINDS: frozenset[OrderType] = frozenset(
    {OrderType.STOP_LOSS, OrderType.TAKE_PROFIT, OrderType.TRAILING_STOP}
)

type VenueParams = Mapping[str, Mapping[str, Any]]
"""Venue fields keyed by the name of the connector they are addressed to."""

NO_VENUE_PARAMS: VenueParams = MappingProxyType({})
_NO_FIELDS: Mapping[str, Any] = MappingProxyType({})


class TimeInForce(StrEnum):
    """How long a limit order may wait on the book.

    A `GTC` order rests until it fills or is cancelled. An `IOC` order fills at
    once for what the book offers up to its price and the rest is cancelled. A
    `POST_ONLY` order is refused by the venue when it would fill at once, so it
    never takes liquidity.
    """

    GTC = "gtc"
    IOC = "ioc"
    POST_ONLY = "post_only"


class TriggerType(StrEnum):
    """The price a trigger level watches.

    `DEFAULT` is the mark price for a trigger entry and a stop-loss, since a
    single trade's wick barely moves it and a level fired by that wick opens
    or closes a position at a loss, and the last trade for a take-profit,
    which closes in profit wherever it fires and reaches a target the mark
    lags under; a venue offering one price alone watches that one.
    """

    DEFAULT = "default"
    LAST_PRICE = "last_price"
    MARK_PRICE = "mark_price"
    INDEX_PRICE = "index_price"


class OrderSide(StrEnum):
    """The direction of an order: buy acquires the base currency, sell parts with it."""

    BUY = "buy"
    SELL = "sell"

    @property
    def opposite(self) -> "OrderSide":
        return OrderSide.SELL if self == OrderSide.BUY else OrderSide.BUY


class OrderProtocol(Protocol):
    """An order resting on the venue, as the snapshot's open orders report it.

    Attributes:
        order_id: The id the venue assigned, which `cancel_order` and
            `modify_order` name the order by.
        symbol: The market the order rests on.
        kind: The kind of order, a protection included.
        trigger_price: The level a triggered order waits on, a trailing
            stop's activation price included; None on an order without a
            trigger and on a trailing stop that trails from its placement,
            as Kraken's does.
        limit_price: The price the order rests at, None on an order that
            goes at market when it fills or triggers.
        quantity: The order's size in the base currency, the part already
            filled included, the size `modify_orders` takes; None on a
            protection that closes whatever the position holds.
        remaining_quantity: What still rests in the base currency, the
            size a cancel and re-place carries; equal to `quantity` on an
            order nothing filled, None where `quantity` is.
        reduce_only: Whether the order can only reduce the position it is
            placed against, which `modify_orders` keeps on the replacement
            whatever the request carries. It is True on a stop-loss, a
            take-profit and a trailing stop, and None on a row whose venue
            states none.
        time_in_force: How long the order may wait on the book. None on a
            market order, on a protection, on a row whose venue states none
            and on a time in force `TimeInForce` does not carry.
        trigger_type: The price `trigger_price` watches; None on an order
            without a trigger and on a row whose venue states none.
        stop_loss_price: The level of the stop-loss attached to the order.
        stop_loss_trigger_type: The price the attached stop-loss watches;
            None where the order carries none and where its row states none.
        take_profit_price: The level of the take-profit attached to the
            order.
        take_profit_trigger_type: The price the attached take-profit
            watches; None where the order carries none and where its row
            states none.
        client_order_id: The id the order was placed with, which `tag_of`
            reads the tag from; None on a venue reporting none and on an
            order placed by hand.
        trailing_distance: The price distance a trailing stop follows the
            price by, in the terms `place_trailing_stop_order` takes its
            `distance`; None on an order that is not a trailing stop and on
            a trailing stop whose reply does not state a price distance.
    """

    order_id: str
    symbol: Symbol
    kind: OrderType
    trigger_price: float | None
    client_order_id: str | None

    @property
    def limit_price(self) -> float | None: ...

    @property
    def quantity(self) -> float | None: ...

    @property
    def reduce_only(self) -> bool | None: ...

    @property
    def remaining_quantity(self) -> float | None: ...

    @property
    def side(self) -> OrderSide | None:
        """The order's side, None for a resting order whose side the venue
        does not state.
        """
        ...

    @property
    def stop_loss_price(self) -> float | None: ...

    @property
    def stop_loss_trigger_type(self) -> TriggerType | None: ...

    @property
    def take_profit_price(self) -> float | None: ...

    @property
    def take_profit_trigger_type(self) -> TriggerType | None: ...

    @property
    def time_in_force(self) -> TimeInForce | None: ...

    @property
    def trailing_distance(self) -> float | None: ...

    @property
    def trigger_type(self) -> TriggerType | None: ...


class ProtectionVenue(Protocol):
    """The venue whose open orders a protection is confirmed against."""

    async def get_open_orders(self, symbols: Iterable[Symbol]) -> list[OrderProtocol]:
        """
        Args:
            symbols: Symbols the read is scoped to.

        Returns:
            A trigger entry is returned only where the venue lists it with the
            other orders.

        Raises:
            ExchangeRecoverableError: If the venue's read fails.
        """
        ...


@dataclass(kw_only=True, frozen=True)
class StopLoss:
    """Closes the position at market once price moves against it to the trigger.

    Attributes:
        reason: The strategy's own word for the exit, carried onto the fill.
    """

    trigger_price: float
    reason: str | None = None
    trigger_type: TriggerType = TriggerType.DEFAULT

    def __post_init__(self) -> None:
        """Refuse a trigger price no venue accepts.

        Raises:
            ValueError: If the trigger price is not positive or is NaN.
        """
        validate_price("trigger_price", self.trigger_price)


@dataclass(kw_only=True, frozen=True)
class TakeProfit:
    """Closes the position at market once price moves in its favour to the trigger.

    Attributes:
        reason: The strategy's own word for the exit, carried onto the fill.
    """

    trigger_price: float
    reason: str | None = None
    trigger_type: TriggerType = TriggerType.DEFAULT

    def __post_init__(self) -> None:
        """Refuse a trigger price no venue accepts.

        Raises:
            ValueError: If the trigger price is not positive or is NaN.
        """
        validate_price("trigger_price", self.trigger_price)


@dataclass(kw_only=True, frozen=True, slots=True)
class OrderPlacement:
    """An order the venue accepted, in the terms it was booked with.

    The price is absent for an order that goes at market, and the trigger price
    for one the venue holds no condition on. The client order id is absent on
    venues that take none, and the reason when the strategy booked the order
    without one.
    """

    order_id: str
    symbol: Symbol
    side: OrderSide
    quantity: float
    kind: OrderType
    price: float | None = None
    trigger_price: float | None = None
    client_order_id: str | None = None
    reason: str | None = None

    def __str__(self) -> str:
        payload: dict[str, object] = {
            "symbol": str(self.symbol),
            "side": self.side,
            "kind": self.kind,
            "qty": self.quantity,
            "order_id": self.order_id,
        }
        if self.price is not None:
            payload["price"] = self.price
        if self.trigger_price is not None:
            payload["trigger"] = self.trigger_price
        if self.reason is not None:
            payload["reason"] = self.reason
        return json.dumps(payload)


@dataclass(kw_only=True, frozen=True, slots=True)
class VenueFill:
    """A fill in the terms the venue reports it.

    The filled value is denominated in the symbol's quote currency and is
    absent on venues that report none. A venue reports what filled, never what
    the order was placed as, so no kind appears here.
    """

    order_id: str
    symbol: Symbol
    side: OrderSide
    quantity: float
    timestamp: datetime | None = None
    filled_value: float | None = None
    client_order_id: str | None = None


@dataclass(kw_only=True, frozen=True, slots=True)
class OrderFill:
    """A fill, in the terms of the order that produced it, handed to the
    order's `when_filled` callback.

    Attributes:
        quantity: What filled, in the base currency.
        kind: The kind of order that filled.
        timestamp: When the fill happened, None on a venue reporting no time.
        filled_value: What the fill was worth, in the symbol's quote currency,
            None on a venue reporting none.
        realised_profit: What the venue booked on the fill, in the symbol's
            margin currency, None where it reported none.
        client_order_id: The id the order was placed with, None on a venue
            taking none.
        reason: The strategy's own word for the order, None when it gave none.
        effect: None where the venue and the account state left it unsettled.
        source: None where it is unsettled.
    """

    order_id: str
    symbol: Symbol
    side: OrderSide
    quantity: float
    kind: OrderType
    timestamp: datetime | None = None
    filled_value: float | None = None
    realised_profit: float | None = None
    client_order_id: str | None = None
    reason: str | None = None
    effect: FillEffect | None = None
    source: FillSource | None = None

    def __str__(self) -> str:
        payload: dict[str, object] = {
            "time": str(self.timestamp),
            "symbol": str(self.symbol),
            "side": self.side,
            "kind": self.kind,
            "qty": self.quantity,
            "order_id": self.order_id,
        }
        if self.effect is not None:
            payload["effect"] = self.effect
        if self.source is not None:
            payload["source"] = self.source
        if self.filled_value is not None:
            payload["value"] = self.filled_value
        if self.realised_profit is not None:
            payload["profit"] = self.realised_profit
        if self.reason is not None:
            payload["reason"] = self.reason
        return json.dumps(payload)


@dataclass(kw_only=True, frozen=True, slots=True)
class Execution:
    """One execution the venue booked against the account, as the snapshot's
    fills report it.

    A venue reports an execution on its own, without pairing an exit to the
    entry it closes, so one execution may close one position and open
    another.

    Attributes:
        execution_id: Identifies this piece of a fill; one order can fill in
            several executions sharing its `order_id`.
        price: The price it filled at.
        quantity: What filled, in the base currency.
        timestamp: When it filled.
        kind: The kind of order that produced it, None on a venue that does
            not say.
        realised_profit: What the venue booked on this execution alone, in
            the symbol's margin currency; zero on one that only opened,
            None on a venue reporting none.
        fee: What the execution cost, in the symbol's margin currency, None
            on a venue reporting none.
        client_order_id: The id the order was placed with, None on an order
            placed outside the strategy.
        effect: What the execution did to the position, None until something
            settles it.
        sequence: Where the venue numbers a symbol's executions in the order
            it booked them, this execution's number; None on an execution the
            venue gave no number.
    """

    execution_id: str
    order_id: str
    symbol: Symbol
    side: OrderSide
    price: float
    quantity: float
    timestamp: datetime
    kind: OrderType | None = None
    realised_profit: float | None = None
    fee: float | None = None
    client_order_id: str | None = None
    effect: FillEffect | None = None
    sequence: int | None = None

    @property
    def venue_order(self) -> tuple[datetime, bool, int, str]:
        """The key ordering a symbol's executions by the time they filled.

        Executions sharing a timestamp come in the order the venue numbered
        them where it did, those it numbered ahead of those it did not, and
        by `execution_id` after that.
        """
        sequence = self.sequence
        return (self.timestamp, sequence is None, sequence or 0, self.execution_id)


class FillDescriber(Protocol):
    """Gives the strategy's reason for a fill the venue produced on its own,
    called as `describe(fill: Execution) -> str | None`.

    A resting entry, limit or trigger, a stop-loss, a take-profit or a
    liquidation fills while no booked action is watching it, so the order's
    reason is out of reach when the fill is read back; the describer is where
    the strategy states it. The venue reports every fill on a declared
    symbol, so a limit or a trigger may belong to an order the strategy never
    placed: None on either disowns it and it goes unreported. A stop-loss,
    take-profit or liquidation acts on the position the strategy manages
    whatever placed it, so None there reports it by the kind of order that
    produced it.
    """

    def __call__(self, fill: Execution) -> str | None:
        """Return the reason for the fill, None when the strategy has none to give.

        Args:
            fill: A fill read back on a symbol the strategy declared, carrying
                the kind of order that produced it and the client order id the
                order was placed with.
        """
        ...


@dataclass(kw_only=True, frozen=True, slots=True)
class OrderRequest:
    """One order inside a batch placement.

    Attributes:
        limit_price: Limit price; a market order when None.
        time_in_force: A market order fills at once whatever it says.
        client_order_id: Caller-assigned order id, unchanged across retried
            attempts, so a venue that rejects a duplicate admits one order
            for the whole sequence.
        params: Venue fields by connector name; the connector the order is
            placed on merges its own through `with_venue_params`.
        is_exit: Whether the order closes exposure the strategy holds, which
            decides the level a refusal of it is reported at.
    """

    symbol: Symbol
    side: OrderSide
    quantity: float
    limit_price: float | None = None
    time_in_force: TimeInForce = TimeInForce.GTC
    reduce_only: bool = False
    stop_loss: StopLoss | None = None
    take_profit: TakeProfit | None = None
    trigger_price: float | None = None
    trigger_type: TriggerType = TriggerType.DEFAULT
    client_order_id: str | None = None
    params: VenueParams = NO_VENUE_PARAMS
    is_exit: bool = False


@dataclass(kw_only=True, frozen=True, slots=True)
class OrderModifyRequest:
    """One resting order to reshape into a replacement order.

    Attributes:
        order_id: Exchange-assigned id of the resting order.
    """

    order_id: str
    order: OrderRequest


def with_venue_params(
    body: Mapping[str, Any],
    params: VenueParams,
    *,
    venue: str,
    reserved: Collection[str],
) -> dict[str, Any]:
    """A field carrying the order itself is never a strategy's to set, so an
    order booked without a stop-loss gains no protection through its venue
    fields.

    Args:
        body: The fields the connector set from the order.
        venue: The name the connector registers under.
        reserved: Every field carrying an order, set on this one or not,
            such as one the connector sets on other orders or one that
            reshapes the position the engine tracks.

    Raises:
        BotCriticalError: If a strategy's field names one the
            connector sets or reserves.
    """
    fields = params.get(venue, _NO_FIELDS)
    overwritten = sorted(name for name in fields if name in body or name in reserved)
    if overwritten:
        raise BotCriticalError(
            f"The order's {venue} params set {', '.join(overwritten)}, which the "
            "connector sets from the order itself; set it through the order "
            "builder and drop it from params()."
        )
    return {**body, **fields}


def with_resting_reduce_only(
    request: OrderModifyRequest, resting: bool | None
) -> OrderRequest:
    """A modification keeps the resting order's reduce-only whatever the
    request carries, so a replacement placed anew goes out with the flag the
    order was read with.

    Args:
        request: The modification, whose `order_id` names the resting order.
        resting: The resting order's `reduce_only`, None where its venue
            states none, in which case the request's flag stands.
    """
    order = request.order
    if resting is None or resting == order.reduce_only:
        return order
    logger.warning(
        "%s: order %s rests with reduce_only=%s; the modification carried "
        "reduce_only=%s and keeps the order's",
        order.symbol,
        request.order_id,
        resting,
        order.reduce_only,
    )
    return replace(order, reduce_only=resting)


def reported_trigger_type(
    word: str | None, names: Mapping[TriggerType, str]
) -> TriggerType | None:
    """The trigger type `names` gives `word` for, None where no entry carries it."""
    return next((kind for kind, name in names.items() if name == word), None)


def venue_trigger_type(
    trigger_type: TriggerType,
    names: Mapping[TriggerType, str],
    *,
    default: str,
    venue: str,
) -> str:
    """A venue triggers only on the prices it names, so a trigger type it does
    not name stops the run before anything is sent.

    Args:
        trigger_type: The type the strategy or the run's configuration set.
        names: The venue's word for each trigger type it offers.
        default: The venue's word for the price `DEFAULT` watches there.

    Raises:
        BotCriticalError: If the venue offers no such trigger type.
    """
    if trigger_type is TriggerType.DEFAULT:
        return default
    name = names.get(trigger_type)
    if name is None:
        offered = ", ".join(sorted(names)) or "its default price alone"
        raise BotCriticalError(
            f"{venue} offers no {trigger_type} trigger; it triggers on {offered}"
        )
    return name


def describe_order(order: OrderRequest) -> str:
    """Name an order as a log reads it: `long limit entry at 96.38`,
    `short trigger entry at 111.43`, `market close of the long`.

    A buy opens a long or closes a short, so the words follow `reduce_only`.
    """
    kind, at = _order_shape(order)
    buy = order.side is OrderSide.BUY
    if order.reduce_only:
        return f"{kind} close of the {'short' if buy else 'long'}{at}"
    return f"{'long' if buy else 'short'} {kind} entry{at}"


def _order_shape(order: OrderRequest) -> tuple[str, str]:
    limit, trigger = order.limit_price, order.trigger_price
    if limit is not None and trigger is not None:
        return "stop-limit", f" at {limit:g} (trigger {trigger:g})"
    if trigger is not None:
        return "trigger", f" at {trigger:g}"
    if limit is not None:
        return "limit", f" at {limit:g}"
    return "market", ""


async def _order_not_filled() -> None:
    return None


type OnFillRead = Callable[["PlacedOrder", "OrderFill | None"], Awaitable[None]]
"""The callback `when_filled` registers: awaited once the order's fill is
read, in the cycle that placed the order, with the placed order and its fill,
None when the order did not fill in that cycle.
"""


@dataclass(kw_only=True, frozen=True, slots=True)
class PlacedOrder:
    """An order the venue accepted, and the means to read its fill.

    Asking for the fill while the order still rests reports None.

    Attributes:
        order_id: The id the venue assigned, which `cancel_order` names the
            order by.
        get_fill: The venue's read of the fill, made on each call.
    """

    order_id: str
    get_fill: Callable[[], Awaitable[VenueFill | None]] = _order_not_filled
    _fill: VenueFill | asyncio.Future[VenueFill | None] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    async def read_fill(self) -> VenueFill | None:
        """Read the fill, the venue being asked once for a fill that is there.

        A read that is out is shared by every caller that asks while it is out,
        and a fill read is kept for the callers after it. A read that finds
        none is not kept, since a resting order can fill before the next caller
        asks.

        Returns:
            The fill, None while the order rests.
        """
        held = self._fill
        if held is None:
            return await self._read_first()
        if isinstance(held, asyncio.Future):
            return await asyncio.shield(held)
        return held

    async def _read_first(self) -> VenueFill | None:
        reading: asyncio.Future[VenueFill | None] = (
            asyncio.get_running_loop().create_future()
        )
        object.__setattr__(self, "_fill", reading)
        try:
            fill = await self.get_fill()
        except BaseException as error:
            object.__setattr__(self, "_fill", None)
            _end_read_with(reading, error)
            raise
        object.__setattr__(self, "_fill", fill)
        reading.set_result(fill)
        return fill


def _end_read_with(
    reading: asyncio.Future[VenueFill | None], error: BaseException
) -> None:
    if isinstance(error, asyncio.CancelledError):
        reading.cancel()
        return
    reading.set_exception(error)
    reading.exception()
