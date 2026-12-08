from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum

from robottraderslab_core import Symbol
from robottraderslab_core.engine import StepCount
from robottraderslab_core.exchanges import BaseExchangeAction, OrderSide
from robottraderslab_core.futures import (
    FuturesMarketOrderAction,
    FuturesOrderBatchAction,
)


class LaneKind(StrEnum):
    """What an order of a lane does to the position of its symbol."""

    ENTRY = "entry"
    EXIT = "exit"
    CLOSE = "close"
    CANCEL = "cancel"
    RESTING = "resting"


@dataclass(slots=True)
class LaneOrder:
    """One booked order of a lane, and what of it is still to send.

    Attributes:
        booked: What the strategy booked: a market order (a batch's member
            included), a close at market, a cancel of the symbol, or what
            rests: a limit or trigger exit, the resting members of a batch
            or a modification whose replacement is an exit.
        index: Its place in the cycle's booking order.
        kind: What it does to the position of its symbol.
        capped: Whether an exit may send no plain part.
        residual: The steps a market exit still has to send.
        batch: The batch the strategy booked it in; None for an order
            booked as its own action.
        rides: Whether what rests is sized alike whatever the market orders
            of its symbols are answered, so it may go in the call carrying
            the market members of its batch.
        follows_all: Whether it was booked without `after`.
        waits_on: The orders of its lane it is sent after.
        pieces: The pieces of a market exit sent so far.
        done: Whether nothing more of it is sent.
    """

    booked: BaseExchangeAction
    index: int
    kind: LaneKind
    capped: bool = False
    residual: StepCount = 0
    batch: FuturesOrderBatchAction | None = None
    rides: bool = False
    follows_all: bool = False
    waits_on: list["LaneOrder"] = field(default_factory=list)
    pieces: int = 0
    done: bool = False

    @property
    def side(self) -> OrderSide:
        """The side of a market order; a close, a cancel and what rests have none."""
        if not isinstance(self.booked, FuturesMarketOrderAction):
            raise TypeError(f"{self.booked} is no market order with a side")
        return self.booked.side

    @property
    def symbol(self) -> Symbol:
        """The symbol the order trades; a batch's resting members name their first."""
        return self.booked.symbol


type Step = tuple[LaneOrder, StepCount, bool]


def is_eligible(order: LaneOrder) -> bool:
    """Whether the order is still to send and every order it waits on is done."""
    return not order.done and all(awaited.done for awaited in order.waits_on)


def sizes_after(orders: Iterable[LaneOrder], sent: LaneOrder) -> bool:
    """Whether an exit of the sent order's symbol, sized from the ledger, is still to send."""
    return any(
        order is not sent
        and not order.done
        and _is_sized_exit(order)
        and sent.symbol in symbols_of(order)
        for order in orders
    )


def symbols_of(order: LaneOrder) -> set[Symbol]:
    """Return the symbols the order trades, each member's for a batch's resting members."""
    booked = order.booked
    if isinstance(booked, FuturesOrderBatchAction):
        return {member.symbol for member in booked.orders}
    return {booked.symbol}


def _is_sized_exit(order: LaneOrder) -> bool:
    return order.kind is LaneKind.EXIT or (
        order.kind is LaneKind.RESTING and not order.rides
    )
