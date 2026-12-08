import asyncio
import logging
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from unittest.mock import Mock

import pytest
from live_cycle_helpers import (
    BTC,
    ETH,
    Booking,
    candles,
    long_position,
    short_position,
)

from robottraderslab.exceptions import (
    ExchangeRecoverableError,
    ExchangeTransientError,
    InsufficientMarginError,
)
from robottraderslab.exchanges import (
    BaseExchangeAction,
    Execution,
    OrderRequest,
    OrderSide,
    OrderType,
    PlacedOrder,
    PositionSnapshot,
    VenueFill,
    report_order_refusal,
)
from robottraderslab.futures import FuturesAccount
from robottraderslab.live.livebot import LiveBot
from robottraderslab.strategies import (
    AccountSnapshot,
    AccountSnapshots,
    BookKeeper,
    PositionSide,
    StrategyRequirements,
    TrackedPosition,
    TrackingId,
    profile_tag,
    tag_of,
)
from robottraderslab_core.engine import position_steps
from robottraderslab_core.exchanges import OHLCVProviderProtocol

pytestmark = pytest.mark.usefixtures("candle_boundary_clock")

HELD = 3.0
ENTRY = 2.0
FLIPPING_ENTRY = 5.0
EXIT = 2.0
PARTLY_FILLED = 1.0
YIELDS_BETWEEN_SEND_AND_ANSWER = 5
PRICE = 100.0
HOLDER = TrackingId("BTC/USDT:USDT@1d#a")
ENTERER = TrackingId("BTC/USDT:USDT@1d#b")
OTHER = TrackingId("BTC/USDT:USDT@1d#c")
HOLDER_TAG = profile_tag("1d", "a")
ENTERER_TAG = profile_tag("1d", "b")
OTHER_TAG = profile_tag("1d", "c")
SELL = OrderSide.SELL
WARNING_OF_A_CUT = "is cut by"
RESTING_PRICE = 90.0
CLOSED_SHARE = 0.5
ETH_QUANTITY = 0.5
TAKE_PROFIT_PRICE = 110.0
STOP_PRICE = 95.0
NO_POSITION = "22002 No position to close"
ENTRY_FILL_READ = f"fill read {ENTERER_TAG}"
TAKE_PROFIT_RESTS = f"rests {ENTERER_TAG}"
HOLDER_EXIT_RESTS = f"rests {HOLDER_TAG}"


class Answer(StrEnum):
    FILLS = "fills"
    PARTLY_FILLS = "partly fills"
    REFUSED = "is refused for margin"
    GIVES_UP = "gives up after its attempts"
    READS_NO_FILL = "fills but its fill cannot be read"


class FakeVenue:
    """A venue holding a signed BTC position whose orders yield before they answer.

    It refuses, when it receives it, a reduce-only order above the position
    it holds, a resting one included; a batch's resting members are judged
    against the position the batch arrives on, as Bitget judges them.
    """

    def __init__(
        self,
        exchange: Mock,
        held: float,
        entry_answer: Answer,
        refused_tags: frozenset[str] = frozenset(),
        held_by_other: float = 0.0,
    ) -> None:
        self.position = held + held_by_other
        self._refused_tags = refused_tags
        self.sent: list[tuple[OrderSide, float, bool]] = []
        self.resting: list[tuple[OrderSide, float, bool]] = []
        self.events: list[str] = []
        self.fill_reads: Counter[str] = Counter()
        self.executions: list[Execution] = []
        if held:
            self.executions.append(
                self._execution("seed", OrderSide.BUY, held, HOLDER_TAG)
            )
        if held_by_other:
            self.executions.append(
                self._execution("other-seed", OrderSide.BUY, held_by_other, OTHER_TAG)
            )
        self._entry_answer = entry_answer
        exchange.place_market_order.side_effect = self.place_market_order
        exchange.place_limit_order.side_effect = self.place_limit_order
        exchange.place_orders.side_effect = self.place_orders
        exchange.get_open_positions.side_effect = self.get_open_positions
        exchange.get_executions_since.side_effect = self.get_executions_since

    async def get_executions_since(
        self, _since: datetime, _symbols: Iterable[Any]
    ) -> list[Execution]:
        return list(self.executions)

    async def get_open_positions(
        self, _symbols: Iterable[Any]
    ) -> dict[Any, PositionSnapshot]:
        return self.positions()

    async def place_market_order(
        self,
        *,
        side: OrderSide,
        quantity: float,
        reduce_only: bool,
        client_order_id: str,
        trigger_price: float | None = None,
        **_ignored: Any,
    ) -> PlacedOrder:
        if trigger_price is not None:
            return await self._rest_answered(
                side, quantity, reduce_only, client_order_id
            )
        self.sent.append((side, quantity, reduce_only))
        order_id = f"market-{len(self.sent)}"
        for _ in range(YIELDS_BETWEEN_SEND_AND_ANSWER):
            await asyncio.sleep(0)
        if reduce_only:
            self._require_reducing(side, quantity)
        answer = self._answer_to(client_order_id)
        if answer is Answer.REFUSED:
            raise InsufficientMarginError("no free margin")
        filled = PARTLY_FILLED if answer is Answer.PARTLY_FILLS else quantity
        self._fill(order_id, side, filled, client_order_id)
        if answer is Answer.GIVES_UP:
            raise ExchangeTransientError("timeout")
        return PlacedOrder(
            order_id=order_id,
            get_fill=self._fill_read(order_id, side, filled, client_order_id, answer),
        )

    async def place_limit_order(
        self,
        *,
        side: OrderSide,
        quantity: float,
        reduce_only: bool,
        client_order_id: str,
        **_ignored: Any,
    ) -> PlacedOrder:
        return await self._rest_answered(side, quantity, reduce_only, client_order_id)

    async def place_orders(
        self, requests: list[OrderRequest]
    ) -> list[PlacedOrder | None]:
        arrived_on = self.position
        return [await self._place_member(request, arrived_on) for request in requests]

    def positions(self) -> dict[Any, PositionSnapshot]:
        if self.position > 0:
            return {BTC: long_position(BTC, self.position)}
        if self.position < 0:
            return {BTC: short_position(BTC, -self.position)}
        return {}

    def snapshots(self, account: FuturesAccount) -> AccountSnapshots:
        return AccountSnapshots(
            {
                account.name: AccountSnapshot(
                    account_name=account.name,
                    positions=self.positions(),
                    executions=list(self.executions),
                    executions_declared=True,
                )
            }
        )

    def _answer_to(self, client_order_id: str) -> Answer | None:
        tag = tag_of(client_order_id)
        if tag in self._refused_tags:
            return Answer.REFUSED
        if tag == ENTERER_TAG:
            return self._entry_answer
        return None

    def _execution(
        self, order_id: str, side: OrderSide, quantity: float, tag: str
    ) -> Execution:
        return Execution(
            execution_id=f"{order_id}-execution",
            order_id=order_id,
            symbol=BTC,
            side=side,
            price=PRICE,
            quantity=quantity,
            timestamp=datetime(2025, 12, 31, tzinfo=UTC),
            kind=OrderType.MARKET,
            client_order_id=BaseExchangeAction(symbol=BTC, tag=tag).client_order_id,
        )

    def _fill(
        self, order_id: str, side: OrderSide, quantity: float, client_order_id: str
    ) -> None:
        self.position += quantity if side is OrderSide.BUY else -quantity
        self.executions.append(
            Execution(
                execution_id=f"{order_id}-execution",
                order_id=order_id,
                symbol=BTC,
                side=side,
                price=PRICE,
                quantity=quantity,
                timestamp=datetime(2026, 1, 1, tzinfo=UTC),
                kind=OrderType.MARKET,
                client_order_id=client_order_id,
            )
        )

    def _fill_read(
        self,
        order_id: str,
        side: OrderSide,
        quantity: float,
        client_order_id: str,
        answer: Answer | None,
    ) -> Any:
        async def read() -> VenueFill | None:
            self.fill_reads[order_id] += 1
            self.events.append(f"fill read {tag_of(client_order_id)}")
            if answer is Answer.READS_NO_FILL:
                return None
            return VenueFill(
                order_id=order_id,
                symbol=BTC,
                side=side,
                quantity=quantity,
                client_order_id=client_order_id,
            )

        return read

    async def _place_member(
        self, request: OrderRequest, arrived_on: float
    ) -> PlacedOrder | None:
        if request.limit_price is not None or request.trigger_price is not None:
            self.sent.append((request.side, request.quantity, request.reduce_only))
            placed = self._rest(
                request.side,
                request.quantity,
                request.reduce_only,
                str(request.client_order_id),
                arrived_on,
            )
            if placed is None:
                report_order_refusal(request, ExchangeRecoverableError(NO_POSITION))
            return placed
        refusal = self._refusal_of(request)
        if refusal is not None:
            self.sent.append((request.side, request.quantity, request.reduce_only))
            report_order_refusal(request, refusal)
            return None
        return await self.place_market_order(
            side=request.side,
            quantity=request.quantity,
            reduce_only=request.reduce_only,
            client_order_id=request.client_order_id,
        )

    def _reduce_only_refusal(
        self, side: OrderSide, quantity: float
    ) -> ExchangeRecoverableError | None:
        if quantity > _closable(side, self.position):
            return ExchangeRecoverableError(
                "40804 the reduce-only order exceeds the position"
            )
        return None

    async def _rest_answered(
        self, side: OrderSide, quantity: float, reduce_only: bool, client_order_id: str
    ) -> PlacedOrder:
        placed = self._rest(side, quantity, reduce_only, client_order_id, self.position)
        for _ in range(YIELDS_BETWEEN_SEND_AND_ANSWER):
            await asyncio.sleep(0)
        if placed is None:
            raise ExchangeRecoverableError(NO_POSITION)
        return placed

    def _rest(
        self,
        side: OrderSide,
        quantity: float,
        reduce_only: bool,
        client_order_id: str,
        arrived_on: float,
    ) -> PlacedOrder | None:
        if reduce_only and quantity > _closable(side, arrived_on):
            return None
        self.resting.append((side, quantity, reduce_only))
        self.events.append(f"rests {tag_of(client_order_id)}")
        return PlacedOrder(order_id=f"resting-{len(self.sent)}")

    def _refusal_of(self, request: OrderRequest) -> ExchangeRecoverableError | None:
        if request.reduce_only:
            refusal = self._reduce_only_refusal(request.side, request.quantity)
            if refusal is not None:
                return refusal
        if self._answer_to(str(request.client_order_id)) is Answer.REFUSED:
            return InsufficientMarginError("no free margin")
        return None

    def _require_reducing(self, side: OrderSide, quantity: float) -> None:
        refusal = self._reduce_only_refusal(side, quantity)
        if refusal is not None:
            raise refusal


class TrackingBooking(Booking):
    """A booking strategy whose profiles a, b and c are tracked on BTC."""

    requirements: StrategyRequirements

    async def setup(self, requirements: StrategyRequirements) -> None:
        await super().setup(requirements)
        self.requirements = requirements
        requirements.tracker.add(
            self._account,
            symbols={HOLDER: BTC, ENTERER: BTC, OTHER: BTC},
            tags={HOLDER: HOLDER_TAG, ENTERER: ENTERER_TAG, OTHER: OTHER_TAG},
        )


@pytest.fixture
def make_venue_holding(exchange: Mock) -> Any:
    def make(
        held: float = HELD,
        entry_answer: Answer = Answer.FILLS,
        refused_tags: frozenset[str] = frozenset(),
        held_by_other: float = 0.0,
    ) -> FakeVenue:
        return FakeVenue(exchange, held, entry_answer, refused_tags, held_by_other)

    return make


@pytest.mark.parametrize(
    ("entry_answer", "position_after"),
    [
        pytest.param(Answer.FILLS, -ENTRY, id="the entry fills"),
        pytest.param(Answer.REFUSED, 0.0, id="the venue refuses the entry"),
    ],
)
def test_a_batch_of_two_exits_and_an_entry_against_the_position_listed_first(
    account, make_venue_holding, caplog, entry_answer, position_after
):
    venue = make_venue_holding(held=1.0, held_by_other=2.0, entry_answer=entry_answer)

    def book(bookkeeper: BookKeeper) -> None:
        bookkeeper.add(
            account.place_orders(
                [
                    account.short_entry(BTC, ENTRY).tag(ENTERER_TAG),
                    _plain_exit(account, 1.0, HOLDER_TAG),
                    _plain_exit(account, 2.0, OTHER_TAG),
                ]
            )
        )

    strategy = _run_cycle(account, book, caplog)

    assert venue.sent == [
        (SELL, 1.0, True),
        (SELL, 2.0, True),
        (SELL, ENTRY, False),
    ]
    assert _errors(caplog) == []
    assert venue.position == position_after
    assert _tracked_steps(strategy, account, venue) == position_steps(
        venue.positions().get(BTC)
    )


def test_a_batch_of_an_exit_and_an_order_of_another_symbol_booked_after_an_entry_against_the_position(
    account, make_venue_holding, caplog
):
    venue = make_venue_holding()

    def book(bookkeeper: BookKeeper) -> None:
        bookkeeper.add(account.short_entry(BTC, ENTRY).tag(ENTERER_TAG))
        bookkeeper.add(
            account.place_orders(
                [_plain_exit(account, HELD, HOLDER_TAG), _resting_eth_entry(account)]
            )
        )

    strategy = _run_cycle(account, book, caplog)

    assert venue.sent == [
        (SELL, HELD, True),
        (OrderSide.BUY, ETH_QUANTITY, False),
        (SELL, ENTRY, False),
    ]
    assert _errors(caplog) == []
    assert venue.position == -ENTRY
    assert _tracked_steps(strategy, account, venue) == position_steps(
        venue.positions().get(BTC)
    )


def test_a_batch_of_an_exit_and_an_order_of_another_symbol_booked_after_the_entry_it_follows(
    account, make_venue_holding, caplog
):
    venue = make_venue_holding()

    def book(bookkeeper: BookKeeper) -> None:
        entry = bookkeeper.add(account.short_entry(BTC, ENTRY).tag(ENTERER_TAG))
        bookkeeper.add(
            account.place_orders(
                [_plain_exit(account, HELD, HOLDER_TAG), _resting_eth_entry(account)]
            ),
            after=entry,
        )

    strategy = _run_cycle(account, book, caplog)

    assert venue.sent == [
        (SELL, ENTRY, False),
        (SELL, HELD - ENTRY, True),
        (OrderSide.BUY, ETH_QUANTITY, False),
        (SELL, ENTRY, False),
    ]
    assert _errors(caplog) == []
    assert venue.position == -ENTRY
    assert _tracked_steps(strategy, account, venue) == position_steps(
        venue.positions().get(BTC)
    )


@pytest.mark.parametrize(
    ("entry_answer", "booked_reduce_only", "sent_after_the_entry", "held", "cut"),
    [
        pytest.param(
            Answer.FILLS,
            False,
            [(SELL, 1.0, True), (SELL, 1.0, False)],
            HELD - ENTRY - EXIT,
            False,
            id="the entry fills, the exit goes reduce-only and plain",
        ),
        pytest.param(
            Answer.FILLS,
            True,
            [(SELL, 1.0, True)],
            HELD - ENTRY - 1.0,
            True,
            id="the entry fills, the exit booked reduce-only is cut",
        ),
        pytest.param(
            Answer.PARTLY_FILLS,
            False,
            [(SELL, 2.0, True)],
            HELD - PARTLY_FILLED - EXIT,
            False,
            id="the entry partly fills",
        ),
        pytest.param(
            Answer.PARTLY_FILLS,
            True,
            [(SELL, 2.0, True)],
            HELD - PARTLY_FILLED - EXIT,
            False,
            id="the entry partly fills, the exit is booked reduce-only",
        ),
        pytest.param(
            Answer.REFUSED,
            False,
            [(SELL, 2.0, True)],
            HELD - EXIT,
            False,
            id="the venue refuses the entry",
        ),
        pytest.param(
            Answer.REFUSED,
            True,
            [(SELL, 2.0, True)],
            HELD - EXIT,
            False,
            id="the venue refuses the entry, the exit is booked reduce-only",
        ),
        pytest.param(
            Answer.GIVES_UP,
            False,
            [(SELL, 1.0, True)],
            HELD - ENTRY - 1.0,
            True,
            id="the entry gives up, its answer never coming",
        ),
        pytest.param(
            Answer.READS_NO_FILL,
            False,
            [(SELL, 1.0, True), (SELL, 1.0, False)],
            HELD - ENTRY - EXIT,
            False,
            id="the entry's fill cannot be read, the position read before the plain rest",
        ),
        pytest.param(
            Answer.READS_NO_FILL,
            True,
            [(SELL, 1.0, True)],
            HELD - ENTRY - 1.0,
            True,
            id="the entry's fill cannot be read, the exit is booked reduce-only",
        ),
    ],
)
def test_an_exit_behind_an_entry_is_sized_from_the_answer_to_the_entry(
    account,
    make_venue_holding,
    caplog,
    entry_answer,
    booked_reduce_only,
    sent_after_the_entry,
    held,
    cut,
):
    venue = make_venue_holding(entry_answer=entry_answer)

    strategy = _run_cycle(
        account,
        _entry_then_exit(account, ENTRY, booked_reduce_only, after_the_entry=True),
        caplog,
    )

    assert venue.sent == [(SELL, ENTRY, False), *sent_after_the_entry]
    assert _errors(caplog) == []
    assert ("skipped after" in caplog.text) is (entry_answer is Answer.GIVES_UP)
    assert (WARNING_OF_A_CUT in caplog.text) is cut
    assert venue.position == held
    assert _tracked_steps(strategy, account, venue) == position_steps(
        venue.positions().get(BTC)
    )


@pytest.mark.parametrize(
    ("booked_reduce_only", "sent_after_the_entry", "held", "cut"),
    [
        pytest.param(
            False,
            [(SELL, 2.0, False)],
            HELD - FLIPPING_ENTRY - EXIT,
            False,
            id="the exit booked plain goes out plain",
        ),
        pytest.param(
            True,
            [],
            HELD - FLIPPING_ENTRY,
            True,
            id="the exit booked reduce-only sends nothing",
        ),
    ],
)
def test_an_exit_behind_an_entry_that_flips_the_position(
    account,
    make_venue_holding,
    caplog,
    booked_reduce_only,
    sent_after_the_entry,
    held,
    cut,
):
    venue = make_venue_holding()

    strategy = _run_cycle(
        account,
        _entry_then_exit(
            account, FLIPPING_ENTRY, booked_reduce_only, after_the_entry=True
        ),
        caplog,
    )

    assert venue.sent == [(SELL, FLIPPING_ENTRY, False), *sent_after_the_entry]
    assert _errors(caplog) == []
    assert (WARNING_OF_A_CUT in caplog.text) is cut
    assert venue.position == held
    assert _tracked_steps(strategy, account, venue) == position_steps(
        venue.positions().get(BTC)
    )


@pytest.mark.parametrize(
    ("booked_reduce_only", "sent_after_the_close", "cut"),
    [
        pytest.param(
            False,
            [(SELL, 0.5, True), (SELL, 0.5, False)],
            False,
            id="booked plain",
        ),
        pytest.param(True, [(SELL, 0.5, True)], True, id="booked reduce-only"),
    ],
)
def test_an_exit_booked_with_no_after_behind_a_close_that_stays_is_sized_from_the_answer(
    account, make_venue_holding, caplog, booked_reduce_only, sent_after_the_close, cut
):
    venue = make_venue_holding()

    def book(bookkeeper: BookKeeper) -> None:
        bookkeeper.add(account.short_entry(BTC, ENTRY).tag(ENTERER_TAG))
        resting = bookkeeper.add(
            account.long_entry(BTC, 1.0).limit(price=RESTING_PRICE).tag(OTHER_TAG)
        )
        bookkeeper.add(
            account.close_position(BTC, CLOSED_SHARE).tag(OTHER_TAG), after=resting
        )
        bookkeeper.add(
            account.long_exit(BTC, 1.0).tag(HOLDER_TAG)
            if booked_reduce_only
            else _plain_exit(account, 1.0, HOLDER_TAG)
        )

    _run_cycle(account, book, caplog)

    assert venue.sent == [
        (SELL, ENTRY, False),
        (SELL, (HELD - ENTRY) * CLOSED_SHARE, True),
        *sent_after_the_close,
    ]
    assert _errors(caplog) == []
    assert (WARNING_OF_A_CUT in caplog.text) is cut


def test_an_exit_on_a_symbol_the_tracker_cannot_anchor_sends_no_plain_part(
    account, exchange, caplog
):
    venue = FakeVenue(exchange, HELD, Answer.FILLS)
    venue.executions.clear()

    _run_cycle(
        account,
        _entry_then_exit(account, FLIPPING_ENTRY, False, after_the_entry=True),
        caplog,
    )

    assert venue.sent == [(SELL, FLIPPING_ENTRY, False)]
    assert WARNING_OF_A_CUT in caplog.text
    assert venue.position == HELD - FLIPPING_ENTRY


def test_two_exits_behind_an_entry_are_sized_one_after_the_other_from_one_answer(
    account, make_venue_holding, caplog
):
    venue = make_venue_holding()

    def book(bookkeeper: BookKeeper) -> None:
        entry = bookkeeper.add(account.short_entry(BTC, ENTRY).tag(ENTERER_TAG))
        for share, tag in ((1.0, HOLDER_TAG), (2.0, OTHER_TAG)):
            bookkeeper.add(_plain_exit(account, share, tag), after=entry)

    _run_cycle(account, book, caplog)

    assert venue.sent == [
        (SELL, ENTRY, False),
        (SELL, 1.0, True),
        (SELL, 2.0, False),
    ]
    assert _errors(caplog) == []
    assert venue.position == HELD - ENTRY - 1.0 - 2.0


def test_an_exit_behind_two_opposing_entries_is_sized_from_the_first_entrys_answer(
    account, make_venue_holding, caplog
):
    venue = make_venue_holding(refused_tags=frozenset({OTHER_TAG}))

    def book(bookkeeper: BookKeeper) -> None:
        first = bookkeeper.add(account.short_entry(BTC, ENTRY).tag(ENTERER_TAG))
        second = bookkeeper.add(account.short_entry(BTC, 1.0).tag(OTHER_TAG))
        bookkeeper.add(_plain_exit(account, EXIT, HOLDER_TAG), after=[first, second])

    strategy = _run_cycle(account, book, caplog)

    assert venue.sent == [
        (SELL, ENTRY, False),
        (SELL, 1.0, False),
        (SELL, 1.0, True),
        (SELL, 1.0, False),
    ]
    assert _errors(caplog) == []
    assert venue.position == HELD - ENTRY - EXIT
    assert _tracked_steps(strategy, account, venue) == position_steps(
        venue.positions().get(BTC)
    )


def test_a_cycle_holding_a_staying_exit_reads_each_fill_once(
    account, make_venue_holding, caplog
):
    venue = make_venue_holding()

    def book(bookkeeper: BookKeeper) -> None:
        entry = bookkeeper.add(account.short_entry(BTC, ENTRY).tag(ENTERER_TAG))
        for share, tag in ((1.0, HOLDER_TAG), (1.0, OTHER_TAG)):
            bookkeeper.add(_plain_exit(account, share, tag), after=entry)

    _run_cycle(account, book, caplog)

    assert len(venue.sent) == 3
    assert set(venue.fill_reads.values()) == {1}
    assert len(venue.fill_reads) == 3


def test_a_cycle_holding_no_staying_exit_reads_each_fill_once(
    account, make_venue_holding, caplog
):
    venue = make_venue_holding()

    def book(bookkeeper: BookKeeper) -> None:
        bookkeeper.add(account.short_entry(BTC, ENTRY).tag(ENTERER_TAG))
        bookkeeper.add(account.long_entry(BTC, 1.0).tag(OTHER_TAG))

    _run_cycle(account, book, caplog)

    assert len(venue.sent) == 2
    assert set(venue.fill_reads.values()) == {1}
    assert len(venue.fill_reads) == 2


class TestARestingExitBookedWithAnEntrySentAtOnce:
    @pytest.mark.parametrize(
        "booked_reduce_only",
        [
            pytest.param(True, id="booked reduce-only"),
            pytest.param(False, id="booked plain"),
        ],
    )
    def test_a_batch_from_flat_rests_its_take_profit_once_the_entry_has_filled(
        self, account, make_venue_holding, caplog, booked_reduce_only
    ):
        venue = make_venue_holding(held=0.0)

        def book(bookkeeper: BookKeeper) -> None:
            bookkeeper.add(
                account.place_orders(
                    [
                        account.long_entry(BTC, ENTRY).tag(ENTERER_TAG),
                        _take_profit(account, ENTRY, booked_reduce_only),
                    ]
                )
            )

        strategy = _run_cycle(account, book, caplog)

        assert venue.resting == [(SELL, ENTRY, True)]
        assert venue.events.index(ENTRY_FILL_READ) < venue.events.index(
            TAKE_PROFIT_RESTS
        )
        assert _errors(caplog) == []
        assert _tracked_steps(strategy, account, venue) == position_steps(
            venue.positions().get(BTC)
        )

    @pytest.mark.parametrize(
        "after",
        [
            pytest.param(None, id="the default waits"),
            pytest.param((), id="booked to wait on nothing"),
        ],
    )
    def test_two_actions_from_flat_rest_the_take_profit_once_the_entry_has_filled(
        self, account, make_venue_holding, caplog, after
    ):
        venue = make_venue_holding(held=0.0)

        def book(bookkeeper: BookKeeper) -> None:
            bookkeeper.add(account.long_entry(BTC, ENTRY).tag(ENTERER_TAG))
            bookkeeper.add(_take_profit(account, ENTRY, False), after=after)

        strategy = _run_cycle(account, book, caplog)

        assert venue.resting == [(SELL, ENTRY, True)]
        assert venue.events.index(ENTRY_FILL_READ) < venue.events.index(
            TAKE_PROFIT_RESTS
        )
        assert _errors(caplog) == []
        assert _tracked_steps(strategy, account, venue) == position_steps(
            venue.positions().get(BTC)
        )

    @pytest.mark.parametrize(
        "booked_reduce_only",
        [
            pytest.param(True, id="booked reduce-only"),
            pytest.param(False, id="booked plain"),
        ],
    )
    def test_a_batch_from_flat_rests_its_stop_once_the_entry_has_filled(
        self, account, make_venue_holding, caplog, booked_reduce_only
    ):
        venue = make_venue_holding(held=0.0)

        def book(bookkeeper: BookKeeper) -> None:
            bookkeeper.add(
                account.place_orders(
                    [
                        account.long_entry(BTC, ENTRY).tag(ENTERER_TAG),
                        account.long_exit(BTC, ENTRY, reduce_only=booked_reduce_only)
                        .trigger(STOP_PRICE)
                        .tag(ENTERER_TAG),
                    ]
                )
            )

        strategy = _run_cycle(account, book, caplog)

        assert venue.resting == [(SELL, ENTRY, True)]
        assert venue.events.index(ENTRY_FILL_READ) < venue.events.index(
            TAKE_PROFIT_RESTS
        )
        assert _errors(caplog) == []
        assert _tracked_steps(strategy, account, venue) == position_steps(
            venue.positions().get(BTC)
        )

    @pytest.mark.parametrize(
        ("booked_reduce_only", "resting"),
        [
            pytest.param(True, [], id="booked reduce-only, nothing rests"),
            pytest.param(
                False, [(SELL, ENTRY, False)], id="booked plain, it rests plain"
            ),
        ],
    )
    def test_a_batch_from_flat_whose_entry_the_venue_refuses_for_margin(
        self, account, make_venue_holding, caplog, booked_reduce_only, resting
    ):
        venue = make_venue_holding(held=0.0, entry_answer=Answer.REFUSED)

        def book(bookkeeper: BookKeeper) -> None:
            bookkeeper.add(
                account.place_orders(
                    [
                        account.long_entry(BTC, ENTRY).tag(ENTERER_TAG),
                        _take_profit(account, ENTRY, booked_reduce_only),
                    ]
                )
            )

        strategy = _run_cycle(account, book, caplog)

        assert venue.resting == resting
        assert _errors(caplog) == []
        assert venue.position == 0.0
        assert _tracked_steps(strategy, account, venue) == 0

    def test_an_exit_above_the_position_held_rests_once_the_entry_growing_it_has_filled(
        self, account, make_venue_holding, caplog
    ):
        venue = make_venue_holding(held=1.0)

        def book(bookkeeper: BookKeeper) -> None:
            bookkeeper.add(account.long_entry(BTC, ENTRY).tag(ENTERER_TAG))
            bookkeeper.add(
                account.long_exit(BTC, 1.0 + ENTRY)
                .limit(price=TAKE_PROFIT_PRICE)
                .tag(HOLDER_TAG)
            )

        strategy = _run_cycle(account, book, caplog)

        assert venue.resting == [(SELL, 1.0 + ENTRY, True)]
        assert venue.events.index(ENTRY_FILL_READ) < venue.events.index(
            HOLDER_EXIT_RESTS
        )
        assert _errors(caplog) == []
        assert _tracked_steps(strategy, account, venue) == position_steps(
            venue.positions().get(BTC)
        )

    def test_an_exit_behind_another_profiles_entry_against_the_position(
        self, account, make_venue_holding, caplog
    ):
        venue = make_venue_holding()

        def book(bookkeeper: BookKeeper) -> None:
            bookkeeper.add(account.short_entry(BTC, ENTRY).tag(ENTERER_TAG))
            bookkeeper.add(
                account.long_exit(BTC, HELD)
                .limit(price=TAKE_PROFIT_PRICE)
                .tag(HOLDER_TAG)
            )

        strategy = _run_cycle(account, book, caplog)

        assert venue.resting == [(SELL, HELD - ENTRY, True)]
        assert venue.events.index(ENTRY_FILL_READ) < venue.events.index(
            HOLDER_EXIT_RESTS
        )
        assert _errors(caplog) == []
        assert WARNING_OF_A_CUT in caplog.text
        assert _tracked_steps(strategy, account, venue) == position_steps(
            venue.positions().get(BTC)
        )


class TestTwoEntriesEachWithItsTakeProfit:
    def test_two_profiles_each_booking_a_batch_from_flat(
        self, account, make_venue_holding, caplog
    ):
        venue = make_venue_holding(held=0.0)

        def book(bookkeeper: BookKeeper) -> None:
            for tag in (HOLDER_TAG, OTHER_TAG):
                bookkeeper.add(
                    account.place_orders(
                        [
                            account.long_entry(BTC, 1.0).tag(tag),
                            account.long_exit(BTC, 1.0)
                            .limit(price=TAKE_PROFIT_PRICE)
                            .tag(tag),
                        ]
                    )
                )

        strategy = _run_cycle(account, book, caplog)

        assert venue.resting == [(SELL, 1.0, True), (SELL, 1.0, True)]
        assert WARNING_OF_A_CUT not in caplog.text
        assert _errors(caplog) == []
        assert _tracked_steps(strategy, account, venue) == position_steps(
            venue.positions().get(BTC)
        )

    def test_one_profile_booking_entry_take_profit_entry_take_profit_from_flat(
        self, account, make_venue_holding, caplog
    ):
        venue = make_venue_holding(held=0.0)

        def book(bookkeeper: BookKeeper) -> None:
            for _ in range(2):
                bookkeeper.add(account.long_entry(BTC, 1.0).tag(HOLDER_TAG))
                bookkeeper.add(
                    account.long_exit(BTC, 1.0)
                    .limit(price=TAKE_PROFIT_PRICE)
                    .tag(HOLDER_TAG)
                )

        strategy = _run_cycle(account, book, caplog)

        assert venue.resting == [(SELL, 1.0, True), (SELL, 1.0, True)]
        assert WARNING_OF_A_CUT not in caplog.text
        assert _errors(caplog) == []
        assert _tracked_steps(strategy, account, venue) == position_steps(
            venue.positions().get(BTC)
        )


class TestARestingExitWhoseSizeTheEntryLeavesAlone:
    def test_in_one_batch_it_rests_before_the_entrys_fill_is_read(
        self, account, make_venue_holding, caplog
    ):
        venue = make_venue_holding(held=2.0)

        def book(bookkeeper: BookKeeper) -> None:
            bookkeeper.add(
                account.place_orders(
                    [
                        account.long_entry(BTC, 1.0).tag(ENTERER_TAG),
                        _take_profit(account, 1.0, True),
                    ]
                )
            )

        _run_cycle(account, book, caplog)

        assert venue.resting == [(SELL, 1.0, True)]
        assert venue.events.index(TAKE_PROFIT_RESTS) < venue.events.index(
            ENTRY_FILL_READ
        )

    def test_booked_to_wait_on_nothing_it_rests_before_the_entrys_fill_is_read(
        self, account, make_venue_holding, caplog
    ):
        venue = make_venue_holding(held=2.0)

        def book(bookkeeper: BookKeeper) -> None:
            bookkeeper.add(account.long_entry(BTC, 1.0).tag(ENTERER_TAG))
            bookkeeper.add(_take_profit(account, 1.0, True), after=())

        _run_cycle(account, book, caplog)

        assert venue.resting == [(SELL, 1.0, True)]
        assert venue.events.index(TAKE_PROFIT_RESTS) < venue.events.index(
            ENTRY_FILL_READ
        )


def _take_profit(account: FuturesAccount, quantity: float, reduce_only: bool) -> Any:
    return (
        account.long_exit(BTC, quantity, reduce_only=reduce_only)
        .limit(price=TAKE_PROFIT_PRICE)
        .tag(ENTERER_TAG)
    )


def _entry_then_exit(
    account: FuturesAccount,
    entry_quantity: float,
    booked_reduce_only: bool,
    *,
    after_the_entry: bool,
) -> Any:
    def book(bookkeeper: BookKeeper) -> None:
        entry = bookkeeper.add(
            account.short_entry(BTC, entry_quantity).tag(ENTERER_TAG)
        )
        exit_order = (
            account.long_exit(BTC, EXIT).tag(HOLDER_TAG)
            if booked_reduce_only
            else _plain_exit(account, EXIT, HOLDER_TAG)
        )
        bookkeeper.add(exit_order, after=entry if after_the_entry else None)

    return book


def _resting_eth_entry(account: FuturesAccount) -> Any:
    return account.long_entry(ETH, ETH_QUANTITY).limit(price=RESTING_PRICE)


def _plain_exit(account: FuturesAccount, share: float, tag: str) -> Any:
    return account.close_tracked_position(
        BTC, TrackedPosition(PositionSide.LONG, share)
    ).tag(tag)


def _run_cycle(
    account: FuturesAccount, book: Any, caplog: pytest.LogCaptureFixture
) -> TrackingBooking:
    strategy = TrackingBooking(account, book, positions=True, open_orders=True)
    provider = Mock(spec=OHLCVProviderProtocol)
    provider.fetch_ohlcv.side_effect = lambda *_: candles(["2024-01-01"]).tz_localize(
        "UTC"
    )
    with caplog.at_level(logging.WARNING):
        asyncio.run(LiveBot(strategy, provider, max_attempts=1, base_delay=0).run())
    return strategy


def _tracked_steps(
    strategy: TrackingBooking, account: FuturesAccount, venue: FakeVenue
) -> int:
    strategy.requirements.tracker.refresh_all(venue.snapshots(account))
    tracker = strategy.requirements.tracker._get_all()[0].tracker
    return sum(
        position_steps(tracker.get(tracking_id))
        for tracking_id in (HOLDER, ENTERER, OTHER)
    )


def _errors(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.ERROR
    ]


def _closable(side: OrderSide, position: float) -> float:
    return max(position if side is SELL else -position, 0.0)
