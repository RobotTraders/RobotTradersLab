import logging
import random
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import datetime, timezone

import pytest

from robottraderslab_core import Symbol
from robottraderslab_core._internal.account_snapshot import AccountSnapshot
from robottraderslab_core._internal.actions.members.tags import profile_tag
from robottraderslab_core._internal.exchange_position_tracker import (
    ExchangePositionTracker,
    ReportedOutside,
)
from robottraderslab_core._internal.position_tracker import TrackedPosition, TrackingId
from robottraderslab_core._internal.quantity import StepCount, to_step_count
from robottraderslab_core.engine import untagged_fill_owner
from robottraderslab_core.exceptions import BotCriticalError
from robottraderslab_core.exchanges import (
    Execution,
    FillEffect,
    OrderSide,
    OrderType,
    PositionSide,
    PositionSnapshot,
    client_order_id_carrying,
)

BTC = Symbol.create("BTC/USDT:USDT")
ETH = Symbol.create("ETH/USDT:USDT")
ALPHA = TrackingId("BTC/USDT:USDT@1d#alpha")
BETA = TrackingId("BTC/USDT:USDT@1d#beta")
RUNG_1 = TrackingId("BTC/USDT:USDT@1h#l1")
RUNG_2 = TrackingId("BTC/USDT:USDT@1h#l2")
RUNG_3 = TrackingId("BTC/USDT:USDT@1h#l3")
RUNG_1_BUY = 1198276.0
RUNG_2_BUY = 1270226.0
TAKE_PROFIT_PIECES = (370640.0, 1140123.0, 957739.0)
RUNGS = (RUNG_1, RUNG_2, RUNG_3)
DRAWN_STOPS = 200
DRAWING_SEED = 1482

T0 = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
T1 = datetime(2026, 1, 1, 0, 1, tzinfo=timezone.utc)
T2 = datetime(2026, 1, 1, 0, 2, tzinfo=timezone.utc)
READ_SINCE = datetime(2025, 10, 3, tzinfo=timezone.utc)
CANDLE_CLOSE = datetime(2026, 1, 2, tzinfo=timezone.utc)
A_LATER_CANDLE_OPEN = CANDLE_CLOSE
FORGET_BEFORE = READ_SINCE
BEFORE_ANY_READ = datetime(2025, 9, 1, tzinfo=timezone.utc)
FIRST_PIECE_AT = datetime(2026, 1, 1, 10, 55, tzinfo=timezone.utc)
BETWEEN_THE_PIECES_AT = datetime(2026, 1, 1, 11, 5, tzinfo=timezone.utc)
SECOND_PIECE_AT = datetime(2026, 1, 1, 11, 20, tzinfo=timezone.utc)
LAST_PIECE_AT = datetime(2026, 1, 1, 11, 30, tzinfo=timezone.utc)
FLATTEN_COMMAND = "`rtlab flatten <bot folder> --external` closes it"
GONE = "BTC/USDT:USDT: the quantity no order of this strategy opened is gone"


@pytest.fixture
def create_execution() -> Callable[..., Execution]:
    def _create_execution(
        *,
        execution_id: str,
        side: OrderSide,
        quantity: float,
        timestamp: datetime,
        effect: FillEffect,
        tag: str | None = None,
        symbol: Symbol = BTC,
        kind: OrderType | None = None,
        sequence: int | None = None,
    ) -> Execution:
        return Execution(
            execution_id=execution_id,
            order_id=execution_id,
            symbol=symbol,
            side=side,
            price=100.0,
            quantity=quantity,
            timestamp=timestamp,
            effect=effect,
            kind=kind,
            client_order_id=client_order_id_carrying(tag) if tag is not None else None,
            sequence=sequence,
        )

    return _create_execution


@pytest.fixture
def create_snapshot() -> Callable[[list[Execution], float | None], AccountSnapshot]:
    def _create_snapshot(
        executions: list[Execution], venue_quantity: float | None
    ) -> AccountSnapshot:
        positions = (
            {}
            if venue_quantity is None
            else {
                BTC: PositionSnapshot(
                    symbol=BTC,
                    side=(
                        PositionSide.LONG if venue_quantity >= 0 else PositionSide.SHORT
                    ),
                    quantity=abs(venue_quantity),
                    average_entry_price=100.0,
                    entry_time=T0,
                    leverage=1.0,
                    liquidation_price=0.0,
                    stop_loss_price=None,
                    take_profit_price=None,
                )
            }
        )
        return AccountSnapshot(
            account_name="test",
            positions=positions,
            executions=executions,
            executions_declared=True,
        )

    return _create_snapshot


@pytest.fixture
def tracker() -> ExchangePositionTracker:
    return _tracker()


class TestCreateValidation:
    def test_an_id_left_without_a_tag_is_refused(self):
        with pytest.raises(BotCriticalError, match="have no tag"):
            ExchangePositionTracker.create(
                {BTC: (ALPHA, BETA)},
                {ALPHA: profile_tag("1h", "a")},
            )

    def test_two_ids_sharing_a_tag_on_one_symbol_are_refused(self):
        with pytest.raises(BotCriticalError, match="share the tag"):
            ExchangePositionTracker.create(
                {BTC: (ALPHA, BETA)},
                {ALPHA: profile_tag("1h", "same"), BETA: profile_tag("1h", "same")},
            )

    def test_the_same_tag_on_two_symbols_is_accepted(self):
        eth_id = TrackingId("ETH/USDT:USDT@1d#alpha")

        tracker = ExchangePositionTracker.create(
            {BTC: (ALPHA,), ETH: (eth_id,)},
            {ALPHA: profile_tag("1h", "same"), eth_id: profile_tag("1h", "same")},
        )

        assert tracker.get(ALPHA) is None


class TestFoldingTaggedFills:
    def test_a_tagged_buy_opens_exposure(
        self, tracker, create_execution, create_snapshot
    ):
        opened = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=3.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )

        tracker.refresh(create_snapshot([opened], venue_quantity=3.0))

        position = tracker.get(ALPHA)
        assert position.side == PositionSide.LONG
        assert position.quantity == 3.0

    def test_a_tagged_sell_reduces_exposure(
        self, tracker, create_execution, create_snapshot
    ):
        opened = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=5.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        reduced = create_execution(
            execution_id="e2",
            side=OrderSide.SELL,
            quantity=2.0,
            timestamp=T1,
            effect="reduce",
            tag="1h-a",
        )

        tracker.refresh(create_snapshot([opened, reduced], venue_quantity=3.0))

        assert tracker.get(ALPHA).quantity == 3.0

    def test_a_short_side_tag_accumulates_negative_exposure(
        self, tracker, create_execution, create_snapshot
    ):
        opened = create_execution(
            execution_id="e1",
            side=OrderSide.SELL,
            quantity=4.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )

        tracker.refresh(create_snapshot([opened], venue_quantity=-4.0))

        position = tracker.get(ALPHA)
        assert position.side == PositionSide.SHORT
        assert position.quantity == 4.0

    def test_an_untagged_fill_credits_no_tracking_id(
        self, tracker, create_execution, create_snapshot
    ):
        untagged = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=5.0,
            timestamp=T0,
            effect="increase",
        )

        tracker.refresh(create_snapshot([untagged], venue_quantity=5.0))

        assert tracker.get(ALPHA) is None
        assert tracker.get(BETA) is None

    def test_each_tag_is_credited_to_its_own_id(
        self, tracker, create_execution, create_snapshot
    ):
        alpha_fill = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=4.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        beta_fill = create_execution(
            execution_id="e2",
            side=OrderSide.BUY,
            quantity=6.0,
            timestamp=T0,
            effect="increase",
            tag="1h-b",
        )

        tracker.refresh(create_snapshot([alpha_fill, beta_fill], venue_quantity=10.0))

        assert tracker.get(ALPHA).quantity == 4.0
        assert tracker.get(BETA).quantity == 6.0

    def test_a_tag_shared_across_symbols_credits_the_fills_own_symbol(
        self, create_execution, create_snapshot
    ):
        eth_id = TrackingId("ETH/USDT:USDT@1d#alpha")
        tracker = ExchangePositionTracker.create(
            {BTC: (ALPHA,), ETH: (eth_id,)},
            {ALPHA: profile_tag("1h", "same"), eth_id: profile_tag("1h", "same")},
        )
        eth_fill = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=2.0,
            timestamp=T0,
            effect="open",
            tag="1h-same",
            symbol=ETH,
        )

        tracker.refresh(create_snapshot([eth_fill], venue_quantity=None))

        assert tracker.get(ALPHA) is None
        assert tracker.get(eth_id).quantity == 2.0


class TestClosingFills:
    def test_a_tagged_close_takes_only_the_id_that_placed_it_to_zero(
        self, tracker, create_execution, create_snapshot
    ):
        alpha_fill = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=4.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        beta_fill = create_execution(
            execution_id="e2",
            side=OrderSide.SELL,
            quantity=4.0,
            timestamp=T1,
            effect="close",
            tag="1h-b",
        )

        tracker.refresh(create_snapshot([alpha_fill, beta_fill], venue_quantity=None))

        assert tracker.get(ALPHA) == TrackedPosition(PositionSide.LONG, 4.0)
        assert tracker.get(BETA) == TrackedPosition(PositionSide.SHORT, 4.0)

    def test_an_untagged_close_still_clears_every_id(
        self, tracker, create_execution, create_snapshot
    ):
        opened = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=4.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        tracker.refresh(create_snapshot([opened], venue_quantity=4.0))

        stop_loss = create_execution(
            execution_id="e2",
            side=OrderSide.SELL,
            quantity=4.0,
            timestamp=T1,
            effect="close",
        )
        tracker.refresh(create_snapshot([opened, stop_loss], venue_quantity=None))

        assert tracker.get(ALPHA) is None


class TestNettedDeclaration:
    @pytest.fixture
    def netted_tracker(self) -> ExchangePositionTracker:
        return _tracker(netted=True)

    def test_tagged_fills_netting_the_venue_to_flat_leave_no_id_holding(
        self, netted_tracker, create_execution, create_snapshot
    ):
        bought = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=4.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        sold = create_execution(
            execution_id="e2",
            side=OrderSide.SELL,
            quantity=4.0,
            timestamp=T1,
            effect="close",
            tag="1h-b",
        )

        netted_tracker.refresh(create_snapshot([bought, sold], venue_quantity=None))

        assert netted_tracker.get(ALPHA) is None
        assert netted_tracker.get(BETA) is None

    def test_a_tagged_fill_crossing_flat_holds_the_remainder_on_its_own_id(
        self, netted_tracker, create_execution, create_snapshot
    ):
        bought = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=4.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        sold = create_execution(
            execution_id="e2",
            side=OrderSide.SELL,
            quantity=6.0,
            timestamp=T1,
            effect="reverse",
            tag="1h-b",
        )

        netted_tracker.refresh(create_snapshot([bought, sold], venue_quantity=-2.0))

        assert netted_tracker.get(ALPHA) is None
        assert netted_tracker.get(BETA) == TrackedPosition(PositionSide.SHORT, 2.0)

    def test_tagged_fills_never_netting_the_venue_to_flat_each_keep_their_side(
        self, netted_tracker, create_execution, create_snapshot
    ):
        bought = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=4.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        sold = create_execution(
            execution_id="e2",
            side=OrderSide.SELL,
            quantity=3.0,
            timestamp=T1,
            effect="reduce",
            tag="1h-b",
        )

        netted_tracker.refresh(create_snapshot([bought, sold], venue_quantity=1.0))

        assert netted_tracker.get(ALPHA) == TrackedPosition(PositionSide.LONG, 4.0)
        assert netted_tracker.get(BETA) == TrackedPosition(PositionSide.SHORT, 3.0)

    def test_a_tagged_fill_taking_the_venue_through_flat_reports_the_outside_share_gone(
        self, netted_tracker, create_execution, create_snapshot, caplog
    ):
        by_hand = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=2.0,
            timestamp=T0,
            effect="open",
        )
        sold = create_execution(
            execution_id="e2",
            side=OrderSide.SELL,
            quantity=2.0,
            timestamp=T1,
            effect="close",
            tag="1h-a",
        )

        with caplog.at_level(logging.INFO):
            _reported_by(
                netted_tracker,
                create_snapshot([by_hand, sold], venue_quantity=None),
                {BTC: ReportedOutside()},
            )

        assert _lines(caplog) == [("WARNING", GONE)]


class TestReEntryAfterAClose:
    def test_a_later_tagged_open_is_credited_after_a_close(
        self, tracker, create_execution, create_snapshot
    ):
        opened = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=4.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        closed = create_execution(
            execution_id="e2",
            side=OrderSide.SELL,
            quantity=4.0,
            timestamp=T1,
            effect="close",
            tag="1h-a",
        )
        tracker.refresh(create_snapshot([opened], venue_quantity=4.0))
        tracker.refresh(create_snapshot([opened, closed], venue_quantity=None))

        reopened = create_execution(
            execution_id="e3",
            side=OrderSide.SELL,
            quantity=2.0,
            timestamp=T2,
            effect="open",
            tag="1h-a",
        )
        tracker.refresh(
            create_snapshot([opened, closed, reopened], venue_quantity=-2.0)
        )

        position = tracker.get(ALPHA)
        assert position.side == PositionSide.SHORT
        assert position.quantity == 2.0


class TestIncrementalRefresh:
    def test_the_same_snapshot_refreshed_twice_leaves_exposure_unchanged(
        self, tracker, create_execution, create_snapshot
    ):
        opened = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=4.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        snapshot = create_snapshot([opened], venue_quantity=4.0)
        tracker.refresh(snapshot)

        tracker.refresh(snapshot)

        assert tracker.get(ALPHA).quantity == 4.0

    def test_a_grown_stream_includes_its_new_tail(
        self, tracker, create_execution, create_snapshot
    ):
        opened = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=4.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        tracker.refresh(create_snapshot([opened], venue_quantity=4.0))

        increased = create_execution(
            execution_id="e2",
            side=OrderSide.BUY,
            quantity=3.0,
            timestamp=T1,
            effect="increase",
            tag="1h-a",
        )
        tracker.refresh(create_snapshot([opened, increased], venue_quantity=7.0))

        assert tracker.get(ALPHA).quantity == 7.0

    def test_an_execution_aged_out_of_the_fetched_window_is_not_forgotten(
        self, tracker, create_execution, create_snapshot
    ):
        opened = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=4.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        tracker.refresh(create_snapshot([opened], venue_quantity=4.0))

        increased = create_execution(
            execution_id="e2",
            side=OrderSide.BUY,
            quantity=3.0,
            timestamp=T1,
            effect="increase",
            tag="1h-a",
        )
        tracker.refresh(create_snapshot([increased], venue_quantity=7.0))

        assert tracker.get(ALPHA).quantity == 7.0

    def test_out_of_order_executions_still_fold_oldest_first(
        self, tracker, create_execution, create_snapshot
    ):
        opened = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=4.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        closed = create_execution(
            execution_id="e2",
            side=OrderSide.SELL,
            quantity=4.0,
            timestamp=T1,
            effect="close",
            tag="1h-a",
        )

        tracker.refresh(create_snapshot([closed, opened], venue_quantity=None))

        assert tracker.get(ALPHA) is None

    def test_two_fills_sharing_a_timestamp_are_each_folded_once(
        self, tracker, create_execution, create_snapshot
    ):
        first = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=1.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        tracker.refresh(create_snapshot([first], venue_quantity=1.0))

        second = create_execution(
            execution_id="e2",
            side=OrderSide.BUY,
            quantity=2.0,
            timestamp=T0,
            effect="increase",
            tag="1h-a",
        )
        tracker.refresh(create_snapshot([first, second], venue_quantity=3.0))

        tracker.refresh(create_snapshot([first, second], venue_quantity=3.0))

        assert tracker.get(ALPHA).quantity == 3.0

    def test_a_fill_landing_late_at_the_latest_timestamp_with_a_lower_id_is_folded_once(
        self, tracker, create_execution, create_snapshot
    ):
        folded = create_execution(
            execution_id="e2",
            side=OrderSide.BUY,
            quantity=1.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        tracker.refresh(create_snapshot([folded], venue_quantity=1.0))
        landed_late = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=2.0,
            timestamp=T0,
            effect="increase",
            tag="1h-a",
        )

        tracker.refresh(create_snapshot([landed_late, folded], venue_quantity=3.0))
        tracker.refresh(create_snapshot([landed_late, folded], venue_quantity=3.0))

        assert tracker.get(ALPHA).quantity == 3.0


class TestFillsSharingATimestamp:
    def test_a_close_the_venue_booked_first_clears_the_id_before_its_reentry(
        self, tracker, create_execution, create_snapshot
    ):
        opened = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=1.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
            sequence=1,
        )
        closed_outside = create_execution(
            execution_id="e3",
            side=OrderSide.SELL,
            quantity=1.0,
            timestamp=T1,
            effect="close",
            sequence=2,
        )
        reopened = create_execution(
            execution_id="e2",
            side=OrderSide.BUY,
            quantity=1.0,
            timestamp=T1,
            effect="open",
            tag="1h-a",
            sequence=3,
        )

        tracker.refresh(
            create_snapshot([opened, closed_outside, reopened], venue_quantity=1.0)
        )

        assert tracker.get(ALPHA) == TrackedPosition(PositionSide.LONG, 1.0)

    def test_fills_the_venue_numbers_none_of_fold_in_the_order_of_their_ids(
        self, tracker, create_execution, create_snapshot
    ):
        opened = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=1.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        closed_outside = create_execution(
            execution_id="e3",
            side=OrderSide.SELL,
            quantity=1.0,
            timestamp=T1,
            effect="close",
        )
        reopened = create_execution(
            execution_id="e2",
            side=OrderSide.BUY,
            quantity=1.0,
            timestamp=T1,
            effect="open",
            tag="1h-a",
        )

        tracker.refresh(
            create_snapshot([opened, closed_outside, reopened], venue_quantity=1.0)
        )

        assert tracker.get(ALPHA) == TrackedPosition(PositionSide.LONG, 2.0)


class TestQuietCandle:
    def test_a_candle_with_no_new_execution_leaves_what_the_candle_before_left(
        self, tracker, create_execution, create_snapshot, caplog
    ):
        opened = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=4.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        by_hand = create_execution(
            execution_id="e2",
            side=OrderSide.BUY,
            quantity=2.0,
            timestamp=T1,
            effect="increase",
        )
        tracker.refresh(create_snapshot([opened, by_hand], venue_quantity=6.0))
        tracker.report(FORGET_BEFORE)
        caplog.clear()

        with caplog.at_level(logging.INFO):
            asking = tracker.refresh(
                create_snapshot([opened, by_hand], venue_quantity=6.0)
            )
            tracker.report(FORGET_BEFORE)

        assert tracker.get(ALPHA) == TrackedPosition(PositionSide.LONG, 4.0)
        assert tracker.get(BETA) is None
        assert not asking
        assert tracker.unanchored_symbols() == frozenset()
        assert _lines(caplog) == [
            (
                "INFO",
                "BTC/USDT:USDT: +2 of the venue's position is held outside this strategy",
            )
        ]

    def test_a_venue_position_moving_with_no_new_execution_is_still_seen(
        self, tracker, create_execution, create_snapshot
    ):
        opened = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=4.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        tracker.refresh(create_snapshot([opened], venue_quantity=4.0))

        moved = tracker.refresh(create_snapshot([opened], venue_quantity=7.0))
        assert moved
        assert tracker.unanchored_symbols() == frozenset({BTC})

        settled = tracker.refresh(create_snapshot([opened], venue_quantity=4.0))
        assert not settled
        assert tracker.unanchored_symbols() == frozenset()

    def test_a_position_read_empty_after_a_held_one_is_unanchored_as_on_a_flat_read(
        self, tracker, create_execution, create_snapshot
    ):
        opened = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=4.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        tracker.refresh(create_snapshot([opened], venue_quantity=4.0))

        asking = tracker.refresh(create_snapshot([opened], venue_quantity=None))

        assert asking
        assert tracker.unanchored_symbols() == frozenset({BTC})

    def test_a_candle_with_no_execution_at_all_leaves_nothing_held(
        self, tracker, create_snapshot
    ):
        tracker.refresh(create_snapshot([], venue_quantity=None))

        asking = tracker.refresh(create_snapshot([], venue_quantity=None))

        assert tracker.get(ALPHA) is None
        assert not asking
        assert tracker.unanchored_symbols() == frozenset()

    def test_a_fill_on_a_symbol_the_tracker_does_not_track_is_ignored(
        self, tracker, create_execution, create_snapshot
    ):
        tracked = create_execution(
            execution_id="b1",
            side=OrderSide.BUY,
            quantity=4.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        untracked = create_execution(
            execution_id="x1",
            side=OrderSide.BUY,
            quantity=9.0,
            timestamp=T1,
            effect="open",
            tag="1h-a",
            symbol=ETH,
        )

        asking = tracker.refresh(
            create_snapshot([tracked, untracked], venue_quantity=4.0)
        )

        assert tracker.get(ALPHA) == TrackedPosition(PositionSide.LONG, 4.0)
        assert not asking
        assert tracker.unanchored_symbols() == frozenset()

    def test_executions_landing_mid_read_are_folded_whatever_the_ends_of_the_read(
        self, tracker, create_execution, create_snapshot
    ):
        opened = create_execution(
            execution_id="b1",
            side=OrderSide.BUY,
            quantity=4.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        eth_fills = [
            create_execution(
                execution_id=f"x{number}",
                side=OrderSide.BUY,
                quantity=1.0,
                timestamp=T0,
                effect="open",
                symbol=ETH,
            )
            for number in (1, 2, 3)
        ]
        tracker.refresh(create_snapshot([opened, *eth_fills], venue_quantity=4.0))
        alpha_buy = create_execution(
            execution_id="b2",
            side=OrderSide.BUY,
            quantity=1.0,
            timestamp=T1,
            effect="increase",
            tag="1h-a",
        )
        beta_sell = create_execution(
            execution_id="b3",
            side=OrderSide.SELL,
            quantity=1.0,
            timestamp=T2,
            effect="decrease",
            tag="1h-b",
        )

        tracker.refresh(
            create_snapshot(
                [opened, alpha_buy, beta_sell, eth_fills[-1]], venue_quantity=4.0
            )
        )

        assert tracker.get(ALPHA) == TrackedPosition(PositionSide.LONG, 5.0)
        assert tracker.get(BETA) == TrackedPosition(PositionSide.SHORT, 1.0)

    def test_a_candle_after_a_widened_read_keeps_what_the_wider_fold_settled(
        self, tracker, create_execution, create_snapshot
    ):
        opened = create_execution(
            execution_id="e2",
            side=OrderSide.BUY,
            quantity=4.0,
            timestamp=T1,
            effect="open",
            tag="1h-a",
        )
        by_hand = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=6.0,
            timestamp=T0,
            effect="open",
        )
        snapshot = create_snapshot([opened], venue_quantity=10.0)
        tracker.refresh(snapshot)
        tracker.widen(
            snapshot, [by_hand, opened], tracker.unanchored_symbols(), READ_SINCE
        )

        asking = tracker.refresh(create_snapshot([opened], venue_quantity=10.0))

        assert tracker.get(ALPHA) == TrackedPosition(PositionSide.LONG, 4.0)
        assert not asking
        assert tracker.unanchored_symbols() == frozenset()


class TestAFillLandingAfterThePositionRead:
    def test_the_symbol_is_unanchored_until_the_position_read_catches_up(
        self, tracker, create_execution, create_snapshot
    ):
        opened = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=4.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        by_hand = create_execution(
            execution_id="e2",
            side=OrderSide.BUY,
            quantity=2.0,
            timestamp=T1,
            effect="increase",
        )
        tracker.refresh(create_snapshot([opened, by_hand], venue_quantity=6.0))
        landed = create_execution(
            execution_id="e3",
            side=OrderSide.BUY,
            quantity=1.0,
            timestamp=T2,
            effect="increase",
            tag="1h-a",
        )

        asking = tracker.refresh(
            create_snapshot([opened, by_hand, landed], venue_quantity=6.0)
        )

        assert asking
        assert tracker.unanchored_symbols() == frozenset({BTC})

    def test_the_share_held_outside_is_what_it_was_once_the_position_read_catches_up(
        self, tracker, create_execution, create_snapshot, caplog
    ):
        opened = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=4.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        by_hand = create_execution(
            execution_id="e2",
            side=OrderSide.BUY,
            quantity=2.0,
            timestamp=T1,
            effect="increase",
        )
        landed = create_execution(
            execution_id="e3",
            side=OrderSide.BUY,
            quantity=1.0,
            timestamp=T2,
            effect="increase",
            tag="1h-a",
        )
        tracker.refresh(create_snapshot([opened, by_hand], venue_quantity=6.0))
        tracker.report(FORGET_BEFORE)
        tracker.refresh(create_snapshot([opened, by_hand, landed], venue_quantity=6.0))
        tracker.report(FORGET_BEFORE)
        caplog.clear()

        with caplog.at_level(logging.INFO):
            asking = tracker.refresh(
                create_snapshot([opened, by_hand, landed], venue_quantity=7.0)
            )
            tracker.report(FORGET_BEFORE)

        assert not asking
        assert tracker.get(ALPHA) == TrackedPosition(PositionSide.LONG, 5.0)
        assert _lines(caplog) == [
            (
                "INFO",
                "BTC/USDT:USDT: +2 of the venue's position is held outside this strategy",
            )
        ]


class TestExactToTheStep:
    def test_a_partial_exit_leaves_exactly_the_step_its_fills_add_up_to(
        self, tracker, create_execution, create_snapshot
    ):
        opened = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=0.00001037,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        reduced = create_execution(
            execution_id="e2",
            side=OrderSide.SELL,
            quantity=0.00001036,
            timestamp=T1,
            effect="reduce",
            tag="1h-a",
        )

        tracker.refresh(create_snapshot([opened, reduced], venue_quantity=1e-8))

        assert tracker.get(ALPHA) == TrackedPosition(PositionSide.LONG, 1e-8)

    def test_a_fill_under_half_a_step_reads_as_flat(
        self, tracker, create_execution, create_snapshot
    ):
        opened = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=4e-9,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )

        tracker.refresh(create_snapshot([opened], venue_quantity=4e-9))

        assert tracker.get(ALPHA) is None


class TestUnownedQuantity:
    def test_a_position_the_read_does_not_explain_waits_for_the_wider_read(
        self, tracker, create_execution, create_snapshot, caplog
    ):
        opened = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=4.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )

        stored = {BTC: ReportedOutside(steps=600000000, fills={"e0": T0})}

        with caplog.at_level(logging.INFO):
            reported = _reported_by(
                tracker, create_snapshot([opened], venue_quantity=10.0), stored
            )

        assert caplog.text == ""
        assert tracker.unanchored_symbols() == frozenset({BTC})
        assert reported == stored

    def test_a_wider_read_reaching_a_flat_moment_attributes_the_whole_position(
        self, tracker, create_execution, create_snapshot, caplog
    ):
        opened = create_execution(
            execution_id="e2",
            side=OrderSide.BUY,
            quantity=4.0,
            timestamp=T1,
            effect="open",
            tag="1h-a",
        )
        by_hand = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=6.0,
            timestamp=T0,
            effect="open",
        )

        with caplog.at_level(logging.INFO):
            _reported_after_widening(
                tracker,
                create_snapshot([opened], venue_quantity=10.0),
                [by_hand, opened],
                {},
            )

        assert tracker.get(ALPHA) == TrackedPosition(PositionSide.LONG, 4.0)
        assert tracker.unanchored_symbols() == frozenset()
        assert _lines(caplog) == [("ERROR", _opened("+6", "2026-01-01 00:00"))]

    def test_a_liquidation_of_what_the_ids_held_reports_nothing(
        self, tracker, create_execution, create_snapshot, caplog
    ):
        opened = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=6.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        liquidated = create_execution(
            execution_id="e2",
            side=OrderSide.SELL,
            quantity=6.0,
            timestamp=T1,
            effect="close",
        )

        with caplog.at_level(logging.INFO):
            _reported_by(
                tracker, create_snapshot([opened, liquidated], venue_quantity=None), {}
            )

        assert caplog.text == ""
        assert tracker.get(ALPHA) is None

    def test_a_round_trip_reported_by_an_earlier_cycle_says_nothing(
        self, tracker, create_execution, create_snapshot, caplog
    ):
        by_hand = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=6.0,
            timestamp=T0,
            effect="open",
        )
        sold_by_hand = create_execution(
            execution_id="e2",
            side=OrderSide.SELL,
            quantity=6.0,
            timestamp=T1,
            effect="close",
        )
        stored = {BTC: ReportedOutside(steps=0, fills={"e1": T0, "e2": T1})}

        with caplog.at_level(logging.INFO):
            reported = _reported_by(
                tracker,
                create_snapshot([by_hand, sold_by_hand], venue_quantity=None),
                stored,
            )

        assert caplog.text == ""
        assert reported == stored

    def test_an_untagged_reversal_leaves_the_far_side_outside_every_id(
        self, tracker, create_execution, create_snapshot
    ):
        opened = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=4.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        reversed_by_hand = create_execution(
            execution_id="e2",
            side=OrderSide.SELL,
            quantity=6.0,
            timestamp=T1,
            effect="close",
        )

        tracker.refresh(
            create_snapshot([opened, reversed_by_hand], venue_quantity=-2.0)
        )

        assert tracker.get(ALPHA) is None
        assert tracker.unanchored_symbols() == frozenset()

    def test_a_position_within_the_read_is_never_reported(
        self, tracker, create_execution, create_snapshot, caplog
    ):
        opened = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=10.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )

        with caplog.at_level(logging.INFO):
            reported = _reported_by(
                tracker, create_snapshot([opened], venue_quantity=10.0), {}
            )

        assert caplog.text == ""
        assert reported == {BTC: ReportedOutside()}

    def test_a_quantity_held_outside_is_named_to_the_step(
        self, create_execution, create_snapshot, caplog
    ):
        by_hand = create_execution(
            execution_id="e1",
            side=OrderSide.SELL,
            quantity=1510763.12345678,
            timestamp=T0,
            effect="open",
        )
        snapshot = create_snapshot([by_hand], venue_quantity=-1510763.12345678)

        with caplog.at_level(logging.INFO):
            reported = _reported_by(_tracker(), snapshot, {})
            _reported_by(_tracker(), snapshot, reported)

        assert caplog.messages == [
            "BTC/USDT:USDT: -1510763.12345678 of the venue's position was opened by "
            "an order this strategy did not place, on 2026-01-01 00:00 UTC; "
            "`rtlab flatten <bot folder> --external` closes it",
            "BTC/USDT:USDT: -1510763.12345678 of the venue's position is held "
            "outside this strategy",
        ]


class TestReportedOutside:
    def test_a_fill_opening_an_outside_quantity_is_written_once_at_error(
        self, create_execution, create_snapshot, caplog
    ):
        by_hand = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=6.0,
            timestamp=T0,
            effect="open",
        )
        snapshot = create_snapshot([by_hand], venue_quantity=6.0)

        with caplog.at_level(logging.INFO):
            first = _reported_by(_tracker(), snapshot, {})
            first_lines = _lines(caplog)
            caplog.clear()
            second = _reported_by(_tracker(), snapshot, first)

        assert first_lines == [("ERROR", _opened("+6", "2026-01-01 00:00"))]
        assert first == {BTC: ReportedOutside(steps=600000000, fills={"e1": T0})}
        assert _lines(caplog) == [("INFO", _held("+6"))]
        assert second == first

    def test_the_fill_taking_it_to_nothing_is_written_once_at_warning(
        self, create_execution, create_snapshot, caplog
    ):
        by_hand = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=6.0,
            timestamp=T0,
            effect="open",
        )
        sold_by_hand = create_execution(
            execution_id="e2",
            side=OrderSide.SELL,
            quantity=6.0,
            timestamp=A_LATER_CANDLE_OPEN,
            effect="close",
        )
        stored = {BTC: ReportedOutside(steps=600000000, fills={"e1": T0})}
        flat = create_snapshot([by_hand, sold_by_hand], venue_quantity=None)

        with caplog.at_level(logging.INFO):
            first = _reported_by(_tracker(), flat, stored)
            first_lines = _lines(caplog)
            caplog.clear()
            _reported_by(_tracker(), flat, first)

        assert first_lines == [("WARNING", GONE)]
        assert first == {
            BTC: ReportedOutside(steps=0, fills={"e1": T0, "e2": A_LATER_CANDLE_OPEN})
        }
        assert caplog.records == []

    def test_a_round_trip_between_two_reads_is_written_gone(
        self, create_execution, create_snapshot, caplog
    ):
        by_hand = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=1.0,
            timestamp=T0,
            effect="open",
        )
        sold_by_hand = create_execution(
            execution_id="e2",
            side=OrderSide.SELL,
            quantity=1.0,
            timestamp=T1,
            effect="close",
        )

        with caplog.at_level(logging.INFO):
            reported = _reported_by(
                _tracker(),
                create_snapshot([by_hand, sold_by_hand], venue_quantity=None),
                {BTC: ReportedOutside()},
            )

        assert _lines(caplog) == [("WARNING", GONE)]
        assert reported == {BTC: ReportedOutside(steps=0, fills={"e1": T0, "e2": T1})}

    def test_news_leaving_the_quantity_last_reported_is_stated_at_info(
        self, create_execution, create_snapshot, caplog
    ):
        by_hand = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=1.0,
            timestamp=T0,
            effect="open",
        )
        sold_by_hand = create_execution(
            execution_id="e2",
            side=OrderSide.SELL,
            quantity=1.0,
            timestamp=T1,
            effect="close",
        )
        bought_again = create_execution(
            execution_id="e3",
            side=OrderSide.BUY,
            quantity=1.0,
            timestamp=T2,
            effect="open",
        )
        stored = {BTC: ReportedOutside(steps=100000000, fills={"e1": T0})}

        with caplog.at_level(logging.INFO):
            reported = _reported_by(
                _tracker(),
                create_snapshot(
                    [by_hand, sold_by_hand, bought_again], venue_quantity=1.0
                ),
                stored,
            )

        assert _lines(caplog) == [("INFO", _held("+1"))]
        assert reported == {
            BTC: ReportedOutside(steps=100000000, fills={"e1": T0, "e2": T1, "e3": T2})
        }

    def test_a_round_trip_with_nothing_reported_before_is_kept_without_a_line(
        self, create_execution, create_snapshot, caplog
    ):
        by_hand = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=1.0,
            timestamp=T0,
            effect="open",
        )
        sold_by_hand = create_execution(
            execution_id="e2",
            side=OrderSide.SELL,
            quantity=1.0,
            timestamp=T1,
            effect="close",
        )

        with caplog.at_level(logging.INFO):
            reported = _reported_by(
                _tracker(),
                create_snapshot([by_hand, sold_by_hand], venue_quantity=None),
                {},
            )

        assert caplog.records == []
        assert reported == {BTC: ReportedOutside(steps=0, fills={"e1": T0, "e2": T1})}

    def test_two_moves_before_one_read_are_written_by_that_read(
        self, create_execution, create_snapshot, caplog
    ):
        by_hand = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=1.0,
            timestamp=T0,
            effect="open",
        )
        added_by_hand = create_execution(
            execution_id="e2",
            side=OrderSide.BUY,
            quantity=0.5,
            timestamp=T1,
            effect="increase",
        )

        with caplog.at_level(logging.INFO):
            reported = _reported_by(
                _tracker(),
                create_snapshot([by_hand, added_by_hand], venue_quantity=1.5),
                {},
            )

        assert _lines(caplog) == [("ERROR", _opened("+1.5", "2026-01-01 00:00"))]
        assert reported == {
            BTC: ReportedOutside(steps=150000000, fills={"e1": T0, "e2": T1})
        }

    def test_a_fill_the_cycle_before_never_settled_is_written_by_the_next(
        self, create_execution, create_snapshot, caplog
    ):
        by_hand = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=1.0,
            timestamp=T0,
            effect="open",
        )
        added_by_hand = create_execution(
            execution_id="e2",
            side=OrderSide.BUY,
            quantity=1.0,
            timestamp=T1,
            effect="increase",
        )
        stored = {BTC: ReportedOutside(steps=100000000, fills={"e1": T0})}

        with caplog.at_level(logging.INFO):
            reported = _reported_by(
                _tracker(),
                create_snapshot([by_hand, added_by_hand], venue_quantity=2.0),
                stored,
            )

        assert _lines(caplog) == [("ERROR", _opened("+2", "2026-01-01 00:00"))]
        assert reported == {
            BTC: ReportedOutside(steps=200000000, fills={"e1": T0, "e2": T1})
        }

    def test_a_fill_published_after_the_read_of_its_window_is_written_when_read(
        self, create_execution, create_snapshot, caplog
    ):
        published_late = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=1.0,
            timestamp=T0,
            effect="open",
        )
        lacking_it = create_snapshot([], venue_quantity=1.0)
        holding_it = create_snapshot([published_late], venue_quantity=1.0)

        with caplog.at_level(logging.INFO):
            at_six = _reported_after_widening(_tracker(), lacking_it, [], {})
            lines_at_six = _lines(caplog)
            caplog.clear()
            at_eight = _reported_by(_tracker(), holding_it, at_six)
            lines_at_eight = _lines(caplog)
            caplog.clear()
            _reported_by(_tracker(), holding_it, at_eight)

        assert lines_at_six == [("INFO", _unexplained("+1"))]
        assert lines_at_eight == [("ERROR", _opened("+1", "2026-01-01 00:00"))]
        assert at_eight == {BTC: ReportedOutside(steps=100000000, fills={"e1": T0})}
        assert _lines(caplog) == [("INFO", _held("+1"))]

    def test_a_quantity_the_fold_cannot_account_for_keeps_its_entry(
        self, create_execution, create_snapshot, caplog
    ):
        opened = create_execution(
            execution_id="e2",
            side=OrderSide.BUY,
            quantity=4.0,
            timestamp=T1,
            effect="open",
            tag="1h-a",
        )
        stored = {BTC: ReportedOutside(steps=600000000, fills={"e1": T0})}

        with caplog.at_level(logging.INFO):
            reported = _reported_after_widening(
                _tracker(),
                create_snapshot([opened], venue_quantity=10.0),
                [opened],
                stored,
            )

        assert _lines(caplog) == [("INFO", _unexplained("+6"))]
        assert reported == {
            BTC: ReportedOutside(steps=600000000, fills={"e1": T0}, unattributed=True)
        }

    def test_a_quantity_older_than_every_read_is_noted_then_written_unattributed(
        self, create_execution, create_snapshot, caplog
    ):
        opened = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=4.0,
            timestamp=T1,
            effect="open",
            tag="1h-a",
        )
        snapshot = create_snapshot([opened], venue_quantity=10.0)

        with caplog.at_level(logging.INFO):
            first = _reported_after_widening(_tracker(), snapshot, [opened], {})
            first_lines = _lines(caplog)
            caplog.clear()
            _reported_after_widening(_tracker(), snapshot, [opened], first)

        assert first_lines == [("INFO", _unexplained("+6"))]
        assert _lines(caplog) == [
            (
                "WARNING",
                "BTC/USDT:USDT: +6 of the venue's position was opened before "
                "2025-10-03 00:00 UTC, as far back as the fill history is read, "
                "and is left unattributed",
            )
        ]

    def test_a_symbol_accounted_for_again_drops_its_unattributed_mark(
        self, create_execution, create_snapshot, caplog
    ):
        by_hand = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=6.0,
            timestamp=T0,
            effect="open",
        )
        stored = {
            BTC: ReportedOutside(steps=600000000, fills={"e1": T0}, unattributed=True)
        }

        with caplog.at_level(logging.INFO):
            reported = _reported_by(
                _tracker(), create_snapshot([by_hand], venue_quantity=6.0), stored
            )

        assert _lines(caplog) == [("INFO", _held("+6"))]
        assert reported == {BTC: ReportedOutside(steps=600000000, fills={"e1": T0})}

    def test_fills_older_than_the_reach_are_forgotten(
        self, create_execution, create_snapshot
    ):
        by_hand = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=6.0,
            timestamp=T0,
            effect="open",
        )
        stored = {
            BTC: ReportedOutside(
                steps=600000000, fills={"e0": BEFORE_ANY_READ, "e1": T0}
            )
        }

        reported = _reported_by(
            _tracker(), create_snapshot([by_hand], venue_quantity=6.0), stored
        )

        assert reported == {BTC: ReportedOutside(steps=600000000, fills={"e1": T0})}


class TestFiredProtectionWithoutLabel:
    @pytest.fixture
    def opened_by_alpha(
        self,
        tracker: ExchangePositionTracker,
        create_execution: Callable[..., Execution],
        create_snapshot: Callable[[list[Execution], float | None], AccountSnapshot],
    ) -> Execution:
        opened = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=10.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        tracker.refresh(create_snapshot([opened], venue_quantity=10.0))
        return opened

    def test_a_stop_loss_closing_part_of_the_only_long_is_credited_to_it(
        self, tracker, create_execution, create_snapshot, opened_by_alpha, caplog
    ):
        stop_loss = create_execution(
            execution_id="e2",
            side=OrderSide.SELL,
            quantity=4.0,
            timestamp=T1,
            effect="close",
            kind=OrderType.STOP_LOSS,
        )

        with caplog.at_level(logging.INFO):
            tracker.refresh(
                create_snapshot([opened_by_alpha, stop_loss], venue_quantity=6.0)
            )

        assert tracker.get(ALPHA) == TrackedPosition(PositionSide.LONG, 6.0)
        assert caplog.records == []

    def test_a_stop_loss_through_flat_clears_every_id_whoever_held_its_side(
        self, tracker, create_execution, create_snapshot
    ):
        executions = [
            create_execution(
                execution_id="e1",
                side=OrderSide.BUY,
                quantity=5.0,
                timestamp=T0,
                effect="open",
                tag="1h-a",
            ),
            create_execution(
                execution_id="e2",
                side=OrderSide.SELL,
                quantity=2.0,
                timestamp=T0,
                effect="close",
                tag="1h-b",
            ),
            create_execution(
                execution_id="e3",
                side=OrderSide.SELL,
                quantity=4.0,
                timestamp=T1,
                effect="close",
                kind=OrderType.STOP_LOSS,
            ),
        ]

        tracker.refresh(create_snapshot(executions, venue_quantity=-1.0))

        assert tracker.get(ALPHA) is None
        assert tracker.get(BETA) is None

    def test_a_take_profit_carrying_the_engines_tag_is_credited_the_same(
        self, tracker, create_execution, create_snapshot, opened_by_alpha
    ):
        take_profit = create_execution(
            execution_id="e2",
            side=OrderSide.SELL,
            quantity=4.0,
            timestamp=T1,
            effect="close",
            kind=OrderType.TAKE_PROFIT,
            tag="tp",
        )

        tracker.refresh(
            create_snapshot([opened_by_alpha, take_profit], venue_quantity=6.0)
        )

        assert tracker.get(ALPHA) == TrackedPosition(PositionSide.LONG, 6.0)

    def test_a_buy_stop_closes_the_short_and_leaves_the_long(
        self, tracker, create_execution, create_snapshot
    ):
        long_opened = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=10.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        short_opened = create_execution(
            execution_id="e2",
            side=OrderSide.SELL,
            quantity=3.0,
            timestamp=T1,
            effect="open",
            tag="1h-b",
        )
        stop_loss = create_execution(
            execution_id="e3",
            side=OrderSide.BUY,
            quantity=3.0,
            timestamp=T2,
            effect="close",
            kind=OrderType.STOP_LOSS,
        )

        tracker.refresh(
            create_snapshot([long_opened, short_opened, stop_loss], venue_quantity=10.0)
        )

        assert tracker.get(ALPHA) == TrackedPosition(PositionSide.LONG, 10.0)
        assert tracker.get(BETA) is None

    def test_several_ids_on_the_closed_side_resolve_to_the_one_the_quantity_equals(
        self, tracker, create_execution, create_snapshot
    ):
        alpha_opened = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=10.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        beta_opened = create_execution(
            execution_id="e2",
            side=OrderSide.BUY,
            quantity=4.0,
            timestamp=T1,
            effect="open",
            tag="1h-b",
        )
        stop_loss = create_execution(
            execution_id="e3",
            side=OrderSide.SELL,
            quantity=4.0,
            timestamp=T2,
            effect="close",
            kind=OrderType.STOP_LOSS,
        )

        tracker.refresh(
            create_snapshot([alpha_opened, beta_opened, stop_loss], venue_quantity=10.0)
        )

        assert tracker.get(ALPHA) == TrackedPosition(PositionSide.LONG, 10.0)
        assert tracker.get(BETA) is None

    def test_a_stop_no_profile_owns_alone_is_shared_among_its_sides_profiles(
        self, tracker, create_execution, create_snapshot, caplog
    ):
        alpha_opened = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=10.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        beta_opened = create_execution(
            execution_id="e2",
            side=OrderSide.BUY,
            quantity=8.0,
            timestamp=T1,
            effect="open",
            tag="1h-b",
        )
        stop_loss = create_execution(
            execution_id="e3",
            side=OrderSide.SELL,
            quantity=4.0,
            timestamp=T2,
            effect="close",
            kind=OrderType.STOP_LOSS,
        )

        with caplog.at_level(logging.INFO):
            _reported_by(
                tracker,
                create_snapshot(
                    [alpha_opened, beta_opened, stop_loss], venue_quantity=14.0
                ),
                {},
            )

        assert tracker.get(ALPHA) == TrackedPosition(PositionSide.LONG, 7.77777778)
        assert tracker.get(BETA) == TrackedPosition(PositionSide.LONG, 6.22222222)
        assert caplog.records == []

    def test_an_unlabelled_fill_of_another_kind_stays_outside(
        self, tracker, create_execution, create_snapshot, opened_by_alpha, caplog
    ):
        by_hand = create_execution(
            execution_id="e2",
            side=OrderSide.SELL,
            quantity=4.0,
            timestamp=T1,
            effect="close",
            kind=OrderType.MARKET,
        )

        with caplog.at_level(logging.INFO):
            _reported_by(
                tracker,
                create_snapshot([opened_by_alpha, by_hand], venue_quantity=6.0),
                {},
            )

        assert tracker.get(ALPHA) == TrackedPosition(PositionSide.LONG, 10.0)
        assert _lines(caplog) == [("ERROR", _opened("-4", "2026-01-01 00:01"))]

    def test_a_protection_carrying_another_bots_tag_stays_outside(
        self, tracker, create_execution, create_snapshot, opened_by_alpha
    ):
        stop_loss = create_execution(
            execution_id="e2",
            side=OrderSide.SELL,
            quantity=4.0,
            timestamp=T1,
            effect="close",
            kind=OrderType.STOP_LOSS,
            tag="1h-other",
        )

        tracker.refresh(
            create_snapshot([opened_by_alpha, stop_loss], venue_quantity=6.0)
        )

        assert tracker.get(ALPHA) == TrackedPosition(PositionSide.LONG, 10.0)

    def test_a_protection_taking_the_venue_through_flat_still_clears_every_id(
        self, tracker, create_execution, create_snapshot, opened_by_alpha
    ):
        stop_loss = create_execution(
            execution_id="e2",
            side=OrderSide.SELL,
            quantity=10.0,
            timestamp=T1,
            effect="close",
            kind=OrderType.STOP_LOSS,
        )

        tracker.refresh(
            create_snapshot([opened_by_alpha, stop_loss], venue_quantity=None)
        )

        assert tracker.get(ALPHA) is None

    def test_a_stop_closing_more_than_the_only_long_holds_is_not_credited_to_it(
        self, tracker, create_execution, create_snapshot
    ):
        alpha_opened = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=4.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        by_hand = create_execution(
            execution_id="e2",
            side=OrderSide.BUY,
            quantity=6.0,
            timestamp=T1,
            effect="open",
            kind=OrderType.MARKET,
        )
        stop_loss = create_execution(
            execution_id="e3",
            side=OrderSide.SELL,
            quantity=6.0,
            timestamp=T2,
            effect="close",
            kind=OrderType.STOP_LOSS,
        )

        tracker.refresh(
            create_snapshot([alpha_opened, by_hand, stop_loss], venue_quantity=4.0)
        )

        assert tracker.get(ALPHA) == TrackedPosition(PositionSide.LONG, 4.0)


class TestProtectionFilledInPieces:
    @pytest.fixture
    def rungs(self) -> ExchangePositionTracker:
        return _rung_tracker(RUNG_1, RUNG_2)

    @pytest.fixture
    def rung_buys(self, create_execution: Callable[..., Execution]) -> list[Execution]:
        return [
            create_execution(
                execution_id="b1",
                side=OrderSide.BUY,
                quantity=RUNG_1_BUY,
                timestamp=T0,
                effect="open",
                tag="1h-l1",
            ),
            create_execution(
                execution_id="b2",
                side=OrderSide.BUY,
                quantity=RUNG_2_BUY,
                timestamp=T0,
                effect="open",
                tag="1h-l2",
            ),
        ]

    def test_the_three_pieces_after_both_rungs_leave_every_id_at_nothing(
        self, rungs, rung_buys, create_snapshot, caplog
    ):
        executions = [*rung_buys, *_take_profit_pieces(3)]

        with caplog.at_level(logging.INFO):
            _reported_by(rungs, create_snapshot(executions, venue_quantity=None), {})

        assert rungs.get(RUNG_1) is None
        assert rungs.get(RUNG_2) is None
        assert _warned(caplog) == []

    def test_two_of_the_pieces_leave_the_rungs_summing_to_the_venue(
        self, rungs, rung_buys, create_snapshot, caplog
    ):
        executions = [*rung_buys, *_take_profit_pieces(2)]

        with caplog.at_level(logging.INFO):
            _reported_by(
                rungs, create_snapshot(executions, venue_quantity=957739.0), {}
            )

        assert rungs.get(RUNG_1) == TrackedPosition(PositionSide.LONG, 464911.77968015)
        assert rungs.get(RUNG_2) == TrackedPosition(PositionSide.LONG, 492827.22031985)
        assert _steps_held(rungs, RUNG_1, RUNG_2) == to_step_count(957739.0)
        assert _warned(caplog) == []

    def test_pieces_read_one_refresh_at_a_time_stay_the_strategys(
        self, rungs, rung_buys, create_snapshot, caplog
    ):
        pieces = _take_profit_pieces(3)

        with caplog.at_level(logging.INFO):
            rungs.refresh(
                create_snapshot([*rung_buys, *pieces[:1]], venue_quantity=2097862.0)
            )
            held_after_one = _steps_held(rungs, RUNG_1, RUNG_2)
            rungs.refresh(
                create_snapshot([*rung_buys, *pieces[:2]], venue_quantity=957739.0)
            )
            held_after_two = _steps_held(rungs, RUNG_1, RUNG_2)
            rungs.refresh(create_snapshot([*rung_buys, *pieces], venue_quantity=None))

        assert held_after_one == to_step_count(2097862.0)
        assert held_after_two == to_step_count(957739.0)
        assert _steps_held(rungs, RUNG_1, RUNG_2) == 0
        assert _warned(caplog) == []

    def test_a_piece_read_again_is_folded_once(
        self, rungs, rung_buys, create_snapshot, caplog
    ):
        snapshot = create_snapshot(
            [*rung_buys, *_take_profit_pieces(2)], venue_quantity=957739.0
        )
        rungs.refresh(snapshot)

        with caplog.at_level(logging.INFO):
            rungs.refresh(snapshot)

        assert rungs.get(RUNG_1) == TrackedPosition(PositionSide.LONG, 464911.77968015)
        assert rungs.get(RUNG_2) == TrackedPosition(PositionSide.LONG, 492827.22031985)
        assert _warned(caplog) == []

    def test_a_piece_the_first_read_lacks_is_shared_once_it_arrives(
        self, rungs, rung_buys, create_snapshot, caplog
    ):
        rungs.refresh(create_snapshot(rung_buys, venue_quantity=2097862.0))
        unanchored_before_the_piece = rungs.unanchored_symbols()

        with caplog.at_level(logging.INFO):
            rungs.refresh(
                create_snapshot(
                    [*rung_buys, *_take_profit_pieces(1)], venue_quantity=2097862.0
                )
            )

        assert unanchored_before_the_piece == frozenset({BTC})
        assert rungs.unanchored_symbols() == frozenset()
        assert _steps_held(rungs, RUNG_1, RUNG_2) == to_step_count(2097862.0)
        assert _warned(caplog) == []

    @pytest.mark.parametrize(
        ("legs", "held_after"),
        [
            ((7.00000007, 13.00000011, 0.33333333), 18.33333348),
            ((1.0, 1.0, 1.0), 0.99999997),
            ((0.00000001, 5.55555555, 2.22222222), 5.77777775),
        ],
    )
    def test_shares_of_odd_legs_always_sum_to_the_side(
        self, create_execution, create_snapshot, legs, held_after
    ):
        tracker = _rung_tracker(RUNG_1, RUNG_2, RUNG_3)
        executions = [
            create_execution(
                execution_id="b1",
                side=OrderSide.BUY,
                quantity=legs[0],
                timestamp=T0,
                effect="open",
                tag="1h-l1",
            ),
            create_execution(
                execution_id="b2",
                side=OrderSide.BUY,
                quantity=legs[1],
                timestamp=T0,
                effect="open",
                tag="1h-l2",
            ),
            create_execution(
                execution_id="b3",
                side=OrderSide.BUY,
                quantity=legs[2],
                timestamp=T0,
                effect="open",
                tag="1h-l3",
            ),
            _protection_piece("p1", 0.7, order_id="o1"),
            _protection_piece("p2", 1.3, order_id="o2"),
            _protection_piece("p3", 0.00000003, order_id="o3"),
        ]

        tracker.refresh(create_snapshot(executions, venue_quantity=held_after))

        assert _steps_held(tracker, RUNG_1, RUNG_2, RUNG_3) == to_step_count(held_after)

    def test_the_steps_the_floor_leaves_go_to_the_largest_remainders(
        self, rungs, create_snapshot
    ):
        executions = [
            *_rung_buys((0.00000007, 0.00000002)),
            _protection_piece("p1", 0.00000006, order_id="o1"),
        ]

        rungs.refresh(create_snapshot(executions, venue_quantity=0.00000003))

        assert rungs.get(RUNG_1) == TrackedPosition(PositionSide.LONG, 0.00000002)
        assert rungs.get(RUNG_2) == TrackedPosition(PositionSide.LONG, 0.00000001)

    def test_pieces_through_flat_are_moved_at_their_last_pieces_time(
        self, tracker, create_execution, create_snapshot, caplog
    ):
        executions = [
            create_execution(
                execution_id="e1",
                side=OrderSide.BUY,
                quantity=3.0,
                timestamp=T0,
                effect="open",
                tag="1h-a",
            ),
            create_execution(
                execution_id="h1",
                side=OrderSide.BUY,
                quantity=2.0,
                timestamp=T0,
                effect="open",
                kind=OrderType.MARKET,
            ),
            replace(
                _protection_piece("s1", 2.0, order_id="stop", kind=OrderType.STOP_LOSS),
                timestamp=T1,
            ),
            replace(
                _protection_piece("s2", 3.0, order_id="stop", kind=OrderType.STOP_LOSS),
                timestamp=CANDLE_CLOSE,
            ),
        ]

        with caplog.at_level(logging.INFO):
            tracker.refresh(create_snapshot(executions, venue_quantity=None))

        assert tracker.get(ALPHA) is None
        assert caplog.records == []

    def test_a_labelled_piece_before_a_protection_of_its_order_is_folded_apart(
        self, tracker, create_execution, create_snapshot
    ):
        beta_close = replace(
            create_execution(
                execution_id="s1",
                side=OrderSide.SELL,
                quantity=2.0,
                timestamp=T2,
                effect="close",
                tag="1h-b",
            ),
            order_id="stop",
        )
        executions = [
            *_alpha_three_and_beta_five(create_execution),
            beta_close,
            _protection_piece("s2", 1.0, order_id="stop", kind=OrderType.STOP_LOSS),
        ]

        tracker.refresh(create_snapshot(executions, venue_quantity=5.0))

        assert tracker.get(ALPHA) == TrackedPosition(PositionSide.LONG, 2.5)
        assert tracker.get(BETA) == TrackedPosition(PositionSide.LONG, 2.5)

    def test_a_step_the_shares_leave_over_goes_to_the_earlier_declared_rung(
        self, rungs, create_execution, create_snapshot
    ):
        executions = [
            create_execution(
                execution_id="b1",
                side=OrderSide.BUY,
                quantity=5.0,
                timestamp=T0,
                effect="open",
                tag="1h-l1",
            ),
            create_execution(
                execution_id="b2",
                side=OrderSide.BUY,
                quantity=5.0,
                timestamp=T0,
                effect="open",
                tag="1h-l2",
            ),
            _protection_piece("p1", 0.00000001, order_id="o1"),
        ]

        rungs.refresh(create_snapshot(executions, venue_quantity=9.99999999))

        assert rungs.get(RUNG_1) == TrackedPosition(PositionSide.LONG, 5.0)
        assert rungs.get(RUNG_2) == TrackedPosition(PositionSide.LONG, 4.99999999)

    @pytest.mark.parametrize("netted", [False, True], ids=["per_profile", "netted"])
    def test_a_stop_in_pieces_equal_to_one_profile_is_that_profiles(
        self, create_execution, create_snapshot, caplog, netted
    ):
        tracker = _tracker(netted=netted)
        executions = [
            *_alpha_three_and_beta_five(create_execution),
            _protection_piece("s1", 1.0, order_id="stop", kind=OrderType.STOP_LOSS),
            _protection_piece("s2", 2.0, order_id="stop", kind=OrderType.STOP_LOSS),
        ]

        with caplog.at_level(logging.INFO):
            tracker.refresh(create_snapshot(executions, venue_quantity=5.0))

        assert tracker.get(ALPHA) is None
        assert tracker.get(BETA) == TrackedPosition(PositionSide.LONG, 5.0)
        assert _warned(caplog) == []

    def test_pieces_naming_no_order_are_folded_one_by_one(
        self, tracker, create_execution, create_snapshot
    ):
        executions = [
            *_alpha_three_and_beta_five(create_execution),
            _protection_piece("s1", 1.0, order_id="", kind=OrderType.STOP_LOSS),
            _protection_piece("s2", 2.0, order_id="", kind=OrderType.STOP_LOSS),
        ]

        tracker.refresh(create_snapshot(executions, venue_quantity=5.0))

        assert tracker.get(ALPHA) == TrackedPosition(PositionSide.LONG, 1.875)
        assert tracker.get(BETA) == TrackedPosition(PositionSide.LONG, 3.125)

    def test_a_protection_taking_the_venue_to_flat_clears_every_rung_past_a_hands_sale(
        self, rungs, rung_buys, create_execution, create_snapshot
    ):
        sold_by_hand = create_execution(
            execution_id="h1",
            side=OrderSide.SELL,
            quantity=370640.0,
            timestamp=T1,
            effect="close",
            kind=OrderType.MARKET,
        )
        executions = [
            *rung_buys,
            sold_by_hand,
            _protection_piece("tp1", 2097862.0, order_id="tp"),
        ]

        rungs.refresh(create_snapshot(executions, venue_quantity=None))

        assert rungs.get(RUNG_1) is None
        assert rungs.get(RUNG_2) is None

    def test_a_protection_carrying_another_bots_tag_stays_outside_on_a_netted_declaration(
        self, rungs, rung_buys, create_execution, create_snapshot, caplog
    ):
        foreign_take_profit = create_execution(
            execution_id="f1",
            side=OrderSide.SELL,
            quantity=370640.0,
            timestamp=T2,
            effect="close",
            kind=OrderType.TAKE_PROFIT,
            tag="1h-foo",
        )

        with caplog.at_level(logging.INFO):
            _reported_by(
                rungs,
                create_snapshot(
                    [*rung_buys, foreign_take_profit], venue_quantity=2097862.0
                ),
                {},
            )

        assert rungs.get(RUNG_1) == TrackedPosition(PositionSide.LONG, RUNG_1_BUY)
        assert rungs.get(RUNG_2) == TrackedPosition(PositionSide.LONG, RUNG_2_BUY)
        assert _lines(caplog) == [("ERROR", _opened("-370640", "2026-01-01 00:02"))]

    def test_short_rungs_closed_in_pieces_keep_their_shares(
        self, rungs, create_execution, create_snapshot
    ):
        executions = [
            create_execution(
                execution_id="b1",
                side=OrderSide.SELL,
                quantity=5.0,
                timestamp=T0,
                effect="open",
                tag="1h-l1",
            ),
            create_execution(
                execution_id="b2",
                side=OrderSide.SELL,
                quantity=3.0,
                timestamp=T0,
                effect="open",
                tag="1h-l2",
            ),
            _buy_protection_piece("p1", 2.0, order_id="o1"),
        ]

        rungs.refresh(create_snapshot(executions, venue_quantity=-6.0))

        assert rungs.get(RUNG_1) == TrackedPosition(PositionSide.SHORT, 3.75)
        assert rungs.get(RUNG_2) == TrackedPosition(PositionSide.SHORT, 2.25)

    def test_a_rung_on_the_other_side_keeps_what_it_holds(
        self, create_execution, create_snapshot
    ):
        tracker = _rung_tracker(RUNG_1, RUNG_2, RUNG_3)
        executions = [
            create_execution(
                execution_id="b1",
                side=OrderSide.BUY,
                quantity=4.0,
                timestamp=T0,
                effect="open",
                tag="1h-l1",
            ),
            create_execution(
                execution_id="b2",
                side=OrderSide.BUY,
                quantity=6.0,
                timestamp=T0,
                effect="open",
                tag="1h-l2",
            ),
            create_execution(
                execution_id="b3",
                side=OrderSide.SELL,
                quantity=2.0,
                timestamp=T1,
                effect="open",
                tag="1h-l3",
            ),
            _protection_piece("p1", 5.0, order_id="o1"),
        ]

        tracker.refresh(create_snapshot(executions, venue_quantity=3.0))

        assert tracker.get(RUNG_1) == TrackedPosition(PositionSide.LONG, 2.0)
        assert tracker.get(RUNG_2) == TrackedPosition(PositionSide.LONG, 3.0)
        assert tracker.get(RUNG_3) == TrackedPosition(PositionSide.SHORT, 2.0)

    def test_a_protection_larger_than_the_rungs_hold_is_held_outside(
        self, rungs, rung_buys, create_execution, create_snapshot, caplog
    ):
        bought_by_hand = create_execution(
            execution_id="h1",
            side=OrderSide.BUY,
            quantity=1000000.0,
            timestamp=T1,
            effect="open",
        )
        executions = [
            *rung_buys,
            bought_by_hand,
            _protection_piece("tp1", 3000000.0, order_id="tp"),
        ]

        with caplog.at_level(logging.INFO):
            _reported_by(
                rungs, create_snapshot(executions, venue_quantity=468502.0), {}
            )

        assert rungs.get(RUNG_1) == TrackedPosition(PositionSide.LONG, RUNG_1_BUY)
        assert rungs.get(RUNG_2) == TrackedPosition(PositionSide.LONG, RUNG_2_BUY)
        assert _lines(caplog) == [("ERROR", _opened("-2000000", "2026-01-01 00:01"))]

    def test_two_protection_orders_in_a_row_are_folded_apart(
        self, tracker, create_execution, create_snapshot
    ):
        executions = [
            *_alpha_three_and_beta_five(create_execution),
            _protection_piece("s1", 1.0, order_id="o1", kind=OrderType.STOP_LOSS),
            _protection_piece("s2", 2.0, order_id="o2", kind=OrderType.STOP_LOSS),
        ]

        tracker.refresh(create_snapshot(executions, venue_quantity=5.0))

        assert tracker.get(ALPHA) == TrackedPosition(PositionSide.LONG, 1.875)
        assert tracker.get(BETA) == TrackedPosition(PositionSide.LONG, 3.125)

    def test_a_tagged_fill_under_the_protections_order_id_is_folded_apart(
        self, tracker, create_execution, create_snapshot
    ):
        tagged_close = replace(
            create_execution(
                execution_id="s2",
                side=OrderSide.SELL,
                quantity=2.0,
                timestamp=T2,
                effect="close",
                tag="1h-b",
            ),
            order_id="stop",
        )
        executions = [
            *_alpha_three_and_beta_five(create_execution),
            _protection_piece("s1", 1.0, order_id="stop", kind=OrderType.STOP_LOSS),
            tagged_close,
        ]

        tracker.refresh(create_snapshot(executions, venue_quantity=5.0))

        assert tracker.get(ALPHA) == TrackedPosition(PositionSide.LONG, 2.625)
        assert tracker.get(BETA) == TrackedPosition(PositionSide.LONG, 2.375)

    def test_two_orders_whose_pieces_interleave_are_each_joined(
        self, create_execution, create_snapshot, caplog
    ):
        executions = [
            *_alpha_three_and_beta_five(create_execution),
            replace(_stop_piece("a1", 1.0, FIRST_PIECE_AT), order_id="alpha-stop"),
            replace(
                _stop_piece("b1", 1.0, BETWEEN_THE_PIECES_AT), order_id="beta-stop"
            ),
            replace(_stop_piece("a2", 2.0, SECOND_PIECE_AT), order_id="alpha-stop"),
            replace(_stop_piece("b2", 1.0, LAST_PIECE_AT), order_id="beta-stop"),
        ]
        tracker = _tracker()

        with caplog.at_level(logging.INFO):
            _reported_by(tracker, create_snapshot(executions, 3.0), {})

        assert caplog.records == []
        assert _held_by_alpha_and_beta(tracker) == [None, 3.0]

    def test_pieces_followed_by_another_fill_in_the_read_are_still_joined(
        self, tracker, create_execution, create_snapshot
    ):
        beta_adds = create_execution(
            execution_id="t1",
            side=OrderSide.BUY,
            quantity=1.0,
            timestamp=T2,
            effect="open",
            tag="1h-b",
        )
        executions = [
            *_alpha_three_and_beta_five(create_execution),
            _protection_piece("s1", 1.0, order_id="stop", kind=OrderType.STOP_LOSS),
            _protection_piece("s2", 2.0, order_id="stop", kind=OrderType.STOP_LOSS),
            beta_adds,
        ]

        tracker.refresh(create_snapshot(executions, venue_quantity=6.0))

        assert tracker.get(ALPHA) is None
        assert tracker.get(BETA) == TrackedPosition(PositionSide.LONG, 6.0)

    def test_pieces_of_a_profiles_stop_read_apart_are_shared_then_given_to_it(
        self, create_execution, create_snapshot, caplog
    ):
        profiles = _alpha_three_and_beta_five(create_execution)
        first_piece = _stop_piece("s1", 1.0, FIRST_PIECE_AT)
        second_piece = _stop_piece("s2", 2.0, SECOND_PIECE_AT)
        at_eleven = _tracker()
        at_twelve = _tracker()

        with caplog.at_level(logging.INFO):
            reported = _reported_by(
                at_eleven, create_snapshot([*profiles, first_piece], 7.0), {}
            )
            _reported_by(
                at_twelve,
                create_snapshot([*profiles, first_piece, second_piece], 5.0),
                reported,
            )

        assert caplog.records == []
        assert _held_by_alpha_and_beta(at_eleven) == [2.625, 4.375]
        assert _held_by_alpha_and_beta(at_twelve) == [None, 5.0]

    def test_pieces_with_another_fill_between_are_joined(
        self, create_execution, create_snapshot, caplog
    ):
        profiles = _alpha_three_and_beta_five(create_execution)
        first_piece = _stop_piece("s1", 1.0, FIRST_PIECE_AT)
        beta_adds = create_execution(
            execution_id="e3",
            side=OrderSide.BUY,
            quantity=1.0,
            timestamp=BETWEEN_THE_PIECES_AT,
            effect="increase",
            tag="1h-b",
        )
        second_piece = _stop_piece("s2", 2.0, SECOND_PIECE_AT)
        at_eleven = _tracker()
        at_twelve = _tracker()

        with caplog.at_level(logging.INFO):
            reported = _reported_by(
                at_eleven, create_snapshot([*profiles, first_piece], 7.0), {}
            )
            _reported_by(
                at_twelve,
                create_snapshot([*profiles, first_piece, beta_adds, second_piece], 6.0),
                reported,
            )

        assert caplog.records == []
        assert _held_by_alpha_and_beta(at_eleven) == [2.625, 4.375]
        assert _held_by_alpha_and_beta(at_twelve) == [None, 6.0]

    def test_pieces_no_profile_owns_whole_fold_where_they_fall(
        self, create_execution, create_snapshot, caplog
    ):
        beta_sells = create_execution(
            execution_id="e3",
            side=OrderSide.SELL,
            quantity=2.0,
            timestamp=BETWEEN_THE_PIECES_AT,
            effect="decrease",
            tag="1h-b",
        )
        executions = [
            *_alpha_three_and_beta_five(create_execution),
            _stop_piece("s1", 3.0, FIRST_PIECE_AT),
            beta_sells,
            _stop_piece("s2", 1.0, SECOND_PIECE_AT),
        ]
        tracker = _tracker()

        with caplog.at_level(logging.INFO):
            _reported_by(tracker, create_snapshot(executions, 2.0), {})

        assert caplog.records == []
        assert _held_by_alpha_and_beta(tracker) == [None, 2.0]

    def test_pieces_a_hands_fill_takes_through_flat_fold_where_they_fall(
        self, create_execution, create_snapshot, caplog
    ):
        alpha_buys = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=3.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        sold_by_hand = create_execution(
            execution_id="h1",
            side=OrderSide.SELL,
            quantity=2.0,
            timestamp=BETWEEN_THE_PIECES_AT,
            effect="close",
            kind=OrderType.MARKET,
        )
        executions = [
            alpha_buys,
            _stop_piece("s1", 2.0, FIRST_PIECE_AT),
            sold_by_hand,
            _stop_piece("s2", 1.0, SECOND_PIECE_AT),
        ]
        tracker = _tracker()

        with caplog.at_level(logging.INFO):
            _reported_by(tracker, create_snapshot(executions, -2.0), {})

        assert _lines(caplog) == [("ERROR", _opened("-2", "2026-01-01 11:05"))]
        assert _held_by_alpha_and_beta(tracker) == [None, None]

    def test_a_fill_only_the_regrouped_fold_moved_outside_is_no_news(
        self, create_execution, create_snapshot, caplog
    ):
        alpha_buys = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=3.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        sold_by_hand = create_execution(
            execution_id="h1",
            side=OrderSide.SELL,
            quantity=2.0,
            timestamp=BETWEEN_THE_PIECES_AT,
            effect="close",
            kind=OrderType.MARKET,
        )
        executions = [
            alpha_buys,
            _stop_piece("s1", 1.0, FIRST_PIECE_AT),
            sold_by_hand,
            _stop_piece("s2", 1.0, SECOND_PIECE_AT),
        ]

        with caplog.at_level(logging.INFO):
            reported = _reported_by(_tracker(), create_snapshot(executions, -1.0), {})

        assert _lines(caplog) == [("ERROR", _opened("-1", "2026-01-01 11:20"))]
        assert reported == {
            BTC: ReportedOutside(steps=-100000000, fills={"s2": SECOND_PIECE_AT})
        }

    def test_a_run_through_flat_beside_a_separated_order_folds_whole(
        self, create_execution, create_snapshot, caplog
    ):
        alpha_buys = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=3.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        beta_buys = create_execution(
            execution_id="e2",
            side=OrderSide.BUY,
            quantity=1.0,
            timestamp=T1,
            effect="open",
            tag="1h-b",
        )
        executions = [
            alpha_buys,
            replace(_stop_piece("x1", 1.0, T1), order_id="first-stop"),
            beta_buys,
            replace(_stop_piece("x2", 1.0, T2), order_id="first-stop"),
            replace(_stop_piece("y1", 4.0, FIRST_PIECE_AT), order_id="second-stop"),
            replace(_stop_piece("y2", 1.0, SECOND_PIECE_AT), order_id="second-stop"),
        ]
        tracker = _tracker()

        with caplog.at_level(logging.INFO):
            _reported_by(tracker, create_snapshot(executions, -3.0), {})

        assert _lines(caplog) == [("ERROR", _opened("-3", "2026-01-01 11:20"))]
        assert _held_by_alpha_and_beta(tracker) == [None, None]

    def test_a_piece_whose_order_never_completes_keeps_its_share(
        self, create_execution, create_snapshot, caplog
    ):
        profiles = _alpha_three_and_beta_five(create_execution)
        only_piece = replace(
            _protection_piece("tp1", 1.0, order_id="take-profit"),
            timestamp=FIRST_PIECE_AT,
        )
        snapshot = create_snapshot([*profiles, only_piece], 7.0)
        at_eleven = _tracker()
        at_twelve = _tracker()
        at_thirteen = _tracker()

        with caplog.at_level(logging.INFO):
            at_eleven_reported = _reported_by(at_eleven, snapshot, {})
            at_twelve_reported = _reported_by(at_twelve, snapshot, at_eleven_reported)
            _reported_by(at_thirteen, snapshot, at_twelve_reported)

        assert caplog.records == []
        assert _held_by_alpha_and_beta(at_eleven) == [2.625, 4.375]
        assert _held_by_alpha_and_beta(at_twelve) == [2.625, 4.375]
        assert _held_by_alpha_and_beta(at_thirteen) == [2.625, 4.375]

    def test_a_hands_fill_between_pieces_is_the_only_error(
        self, create_execution, create_snapshot, caplog
    ):
        profiles = _alpha_three_and_beta_five(create_execution)
        first_piece = _stop_piece("s1", 1.0, FIRST_PIECE_AT)
        bought_by_hand = create_execution(
            execution_id="h1",
            side=OrderSide.BUY,
            quantity=1.0,
            timestamp=BETWEEN_THE_PIECES_AT,
            effect="increase",
            kind=OrderType.MARKET,
        )
        second_piece = _stop_piece("s2", 2.0, SECOND_PIECE_AT)
        at_eleven = _tracker()
        at_twelve = _tracker()

        with caplog.at_level(logging.INFO):
            reported = _reported_by(
                at_eleven, create_snapshot([*profiles, first_piece], 7.0), {}
            )
            lines_at_eleven = _lines(caplog)
            caplog.clear()
            _reported_by(
                at_twelve,
                create_snapshot(
                    [*profiles, first_piece, bought_by_hand, second_piece], 6.0
                ),
                reported,
            )

        assert lines_at_eleven == []
        assert _lines(caplog) == [("ERROR", _opened("+1", "2026-01-01 11:05"))]
        assert _held_by_alpha_and_beta(at_eleven) == [2.625, 4.375]
        assert _held_by_alpha_and_beta(at_twelve) == [None, 5.0]

    def test_a_hands_sell_alone_is_written_once_at_error(
        self, create_execution, create_snapshot, caplog
    ):
        profiles = _alpha_three_and_beta_five(create_execution)
        sold_by_hand = create_execution(
            execution_id="h1",
            side=OrderSide.SELL,
            quantity=1.0,
            timestamp=FIRST_PIECE_AT,
            effect="decrease",
            kind=OrderType.MARKET,
        )
        snapshot = create_snapshot([*profiles, sold_by_hand], 7.0)
        first = _tracker()
        second = _tracker()

        with caplog.at_level(logging.INFO):
            reported = _reported_by(first, snapshot, {})
            first_lines = _lines(caplog)
            caplog.clear()
            _reported_by(second, snapshot, reported)

        assert first_lines == [("ERROR", _opened("-1", "2026-01-01 10:55"))]
        assert _lines(caplog) == [("INFO", _held("-1"))]
        assert _held_by_alpha_and_beta(first) == [3.0, 5.0]
        assert _held_by_alpha_and_beta(second) == [3.0, 5.0]

    def test_a_protection_larger_than_its_side_is_held_outside(
        self, create_execution, create_snapshot, caplog
    ):
        bought_by_hand = create_execution(
            execution_id="h1",
            side=OrderSide.BUY,
            quantity=6.0,
            timestamp=FIRST_PIECE_AT,
            effect="increase",
            kind=OrderType.MARKET,
        )
        stop = _stop_piece("s1", 10.0, SECOND_PIECE_AT)
        tracker = _tracker()

        with caplog.at_level(logging.INFO):
            _reported_by(
                tracker,
                create_snapshot(
                    [
                        *_alpha_three_and_beta_five(create_execution),
                        bought_by_hand,
                        stop,
                    ],
                    4.0,
                ),
                {},
            )

        assert _lines(caplog) == [("ERROR", _opened("-4", "2026-01-01 10:55"))]
        assert _held_by_alpha_and_beta(tracker) == [3.0, 5.0]


def _drawn_stops() -> list[tuple[tuple[int, int, int], list[int]]]:
    draws = random.Random(DRAWING_SEED)
    stops: list[tuple[tuple[int, int, int], list[int]]] = []
    while len(stops) < DRAWN_STOPS:
        held = (draws.randint(1, 20), draws.randint(1, 20), draws.randint(1, 20))
        pieces = [draws.randint(1, 10) for _ in range(draws.randint(2, 4))]
        if sum(pieces) < sum(held) and _owner_of_the_whole_stop(held, pieces) is None:
            stops.append((held, pieces))
    return stops


def _owner_of_the_whole_stop(
    held: tuple[int, ...], pieces: list[int]
) -> TrackingId | None:
    held_steps = [to_step_count(float(quantity)) for quantity in held]
    return untagged_fill_owner(
        zip(RUNGS, held_steps, strict=True),
        sum(held_steps),
        -to_step_count(float(sum(pieces))),
        OrderType.STOP_LOSS,
        None,
    )


class TestPiecesNoProfileOwnsWhole:
    def test_pieces_taking_the_venue_through_flat_clear_every_profile_with_no_line(
        self, tracker, create_execution, create_snapshot, caplog
    ):
        executions = [
            *_alpha_three_and_beta_five(create_execution),
            _protection_piece("s1", 4.0, order_id="stop", kind=OrderType.STOP_LOSS),
            _protection_piece("s2", 4.0, order_id="stop", kind=OrderType.STOP_LOSS),
        ]

        with caplog.at_level(logging.INFO):
            tracker.refresh(create_snapshot(executions, venue_quantity=None))

        assert tracker.get(ALPHA) is None
        assert tracker.get(BETA) is None
        assert _warned(caplog) == []

    @pytest.mark.parametrize("netted", [False, True], ids=["per_profile", "netted"])
    def test_pieces_each_equal_to_a_profile_go_to_those_profiles(
        self, create_snapshot, caplog, netted
    ):
        tracker = _rung_tracker(*RUNGS, netted=netted)
        executions = [
            *_rung_buys((3.0, 5.0, 2.0)),
            _protection_piece("s1", 3.0, order_id="stop", kind=OrderType.STOP_LOSS),
            _protection_piece("s2", 5.0, order_id="stop", kind=OrderType.STOP_LOSS),
        ]

        with caplog.at_level(logging.INFO):
            tracker.refresh(create_snapshot(executions, venue_quantity=2.0))

        assert tracker.get(RUNG_1) is None
        assert tracker.get(RUNG_2) is None
        assert tracker.get(RUNG_3) == TrackedPosition(PositionSide.LONG, 2.0)
        assert _warned(caplog) == []

    @pytest.mark.parametrize(("held", "pieces"), _drawn_stops())
    def test_a_per_profile_stop_no_profile_owns_whole_folds_as_its_pieces(
        self, create_snapshot, held, pieces
    ):
        joined = _rung_tracker(*RUNGS, netted=False)
        piece_by_piece = _rung_tracker(*RUNGS, netted=False)

        joined.refresh(
            create_snapshot(_stop_in_pieces(held, pieces, joined=True), None)
        )
        piece_by_piece.refresh(
            create_snapshot(_stop_in_pieces(held, pieces, joined=False), None)
        )

        assert [joined.get(rung) for rung in RUNGS] == [
            piece_by_piece.get(rung) for rung in RUNGS
        ]


class TestMultipleSymbols:
    def test_each_symbol_is_folded_independently(self, create_execution):
        eth = Symbol.create("ETH/USDT:USDT")
        gamma = TrackingId("ETH/USDT:USDT@1d#gamma")
        tracker = ExchangePositionTracker.create(
            {BTC: (ALPHA,), eth: (gamma,)},
            {ALPHA: profile_tag("1h", "a"), gamma: profile_tag("1h", "g")},
        )
        btc_fill = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=3.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        )
        eth_fill = create_execution(
            execution_id="e2",
            side=OrderSide.BUY,
            quantity=5.0,
            timestamp=T0,
            effect="open",
            tag="1h-g",
            symbol=eth,
        )
        snapshot = AccountSnapshot(
            account_name="test",
            positions={
                BTC: PositionSnapshot(
                    symbol=BTC,
                    side=PositionSide.LONG,
                    quantity=3.0,
                    average_entry_price=100.0,
                    entry_time=T0,
                    leverage=1.0,
                    liquidation_price=0.0,
                    stop_loss_price=None,
                    take_profit_price=None,
                ),
                eth: PositionSnapshot(
                    symbol=eth,
                    side=PositionSide.LONG,
                    quantity=5.0,
                    average_entry_price=100.0,
                    entry_time=T0,
                    leverage=1.0,
                    liquidation_price=0.0,
                    stop_loss_price=None,
                    take_profit_price=None,
                ),
            },
            executions=[btc_fill, eth_fill],
            executions_declared=True,
        )

        tracker.refresh(snapshot)

        assert tracker.get(ALPHA).quantity == 3.0
        assert tracker.get(gamma).quantity == 5.0

    def test_a_tag_declared_for_another_symbol_is_not_credited(
        self, create_execution, create_snapshot
    ):
        eth = Symbol.create("ETH/USDT:USDT")
        gamma = TrackingId("ETH/USDT:USDT@1d#gamma")
        tracker = ExchangePositionTracker.create(
            {BTC: (ALPHA,), eth: (gamma,)},
            {ALPHA: profile_tag("1h", "a"), gamma: profile_tag("1h", "g")},
        )
        mistagged = create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=3.0,
            timestamp=T0,
            effect="open",
            tag="1h-g",
        )

        tracker.refresh(create_snapshot([mistagged], venue_quantity=3.0))

        assert tracker.get(ALPHA) is None
        assert tracker.get(gamma) is None


def _tracker(*, netted: bool = False) -> ExchangePositionTracker:
    return ExchangePositionTracker.create(
        {BTC: (ALPHA, BETA)},
        {ALPHA: profile_tag("1h", "a"), BETA: profile_tag("1h", "b")},
        netted=netted,
    )


def _rung_tracker(
    *rung_ids: TrackingId, netted: bool = True
) -> ExchangePositionTracker:
    return ExchangePositionTracker.create(
        {BTC: rung_ids},
        {rung_id: profile_tag("1h", rung_id.rsplit("#", 1)[1]) for rung_id in rung_ids},
        netted=netted,
    )


def _take_profit_pieces(count: int) -> list[Execution]:
    return [
        _protection_piece(f"tp{number}", quantity, order_id="take-profit")
        for number, quantity in enumerate(TAKE_PROFIT_PIECES[:count], start=1)
    ]


def _warned(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.WARNING
    ]


def _steps_held(
    tracker: ExchangePositionTracker, *tracking_ids: TrackingId
) -> StepCount:
    positions = [tracker.get(tracking_id) for tracking_id in tracking_ids]
    return sum(
        to_step_count(position.quantity)
        for position in positions
        if position is not None
    )


def _protection_piece(
    execution_id: str,
    quantity: float,
    *,
    order_id: str,
    kind: OrderType = OrderType.TAKE_PROFIT,
) -> Execution:
    return Execution(
        execution_id=execution_id,
        order_id=order_id,
        symbol=BTC,
        side=OrderSide.SELL,
        price=100.0,
        quantity=quantity,
        timestamp=T2,
        effect="close",
        kind=kind,
    )


def _buy_protection_piece(
    execution_id: str, quantity: float, *, order_id: str
) -> Execution:
    return replace(
        _protection_piece(execution_id, quantity, order_id=order_id),
        side=OrderSide.BUY,
    )


def _alpha_three_and_beta_five(
    create_execution: Callable[..., Execution],
) -> list[Execution]:
    return [
        create_execution(
            execution_id="e1",
            side=OrderSide.BUY,
            quantity=3.0,
            timestamp=T0,
            effect="open",
            tag="1h-a",
        ),
        create_execution(
            execution_id="e2",
            side=OrderSide.BUY,
            quantity=5.0,
            timestamp=T1,
            effect="open",
            tag="1h-b",
        ),
    ]


def _rung_buys(quantities: tuple[float, ...]) -> list[Execution]:
    return [
        Execution(
            execution_id=f"b{number}",
            order_id=f"b{number}",
            symbol=BTC,
            side=OrderSide.BUY,
            price=100.0,
            quantity=quantity,
            timestamp=T0,
            effect="open",
            client_order_id=client_order_id_carrying(f"1h-l{number}"),
        )
        for number, quantity in enumerate(quantities, start=1)
    ]


def _stop_in_pieces(
    held: tuple[int, ...], pieces: list[int], *, joined: bool
) -> list[Execution]:
    return [
        *_rung_buys(tuple(float(quantity) for quantity in held)),
        *(
            _protection_piece(
                f"s{number}",
                float(quantity),
                order_id="stop" if joined else f"stop-{number}",
                kind=OrderType.STOP_LOSS,
            )
            for number, quantity in enumerate(pieces, start=1)
        ),
    ]


def _reported_by(
    tracker: ExchangePositionTracker,
    snapshot: AccountSnapshot,
    stored: Mapping[str, ReportedOutside],
) -> dict[Symbol, ReportedOutside]:
    tracker.refresh(snapshot)
    tracker.restore_reported(stored)
    return dict(tracker.report(FORGET_BEFORE))


def _reported_after_widening(
    tracker: ExchangePositionTracker,
    snapshot: AccountSnapshot,
    executions: list[Execution],
    stored: Mapping[str, ReportedOutside],
) -> dict[Symbol, ReportedOutside]:
    tracker.refresh(snapshot)
    tracker.widen(snapshot, executions, tracker.unanchored_symbols(), READ_SINCE)
    tracker.restore_reported(stored)
    return dict(tracker.report(FORGET_BEFORE))


def _lines(caplog: pytest.LogCaptureFixture) -> list[tuple[str, str]]:
    return [(record.levelname, record.getMessage()) for record in caplog.records]


def _opened(quantity: str, moment: str) -> str:
    return (
        f"BTC/USDT:USDT: {quantity} of the venue's position was opened by an order "
        f"this strategy did not place, on {moment} UTC; {FLATTEN_COMMAND}"
    )


def _held(quantity: str) -> str:
    return (
        f"BTC/USDT:USDT: {quantity} of the venue's position is held outside "
        "this strategy"
    )


def _unexplained(quantity: str) -> str:
    return (
        f"BTC/USDT:USDT: {quantity} of the venue's position is explained by no "
        "fill read since 2025-10-03 00:00 UTC, and the next cycle reads the fills "
        "again"
    )


def _stop_piece(execution_id: str, quantity: float, timestamp: datetime) -> Execution:
    return replace(
        _protection_piece(
            execution_id, quantity, order_id="stop", kind=OrderType.STOP_LOSS
        ),
        timestamp=timestamp,
    )


def _held_by_alpha_and_beta(
    tracker: ExchangePositionTracker,
) -> list[float | None]:
    return [
        None if position is None else position.quantity
        for position in (tracker.get(ALPHA), tracker.get(BETA))
    ]
