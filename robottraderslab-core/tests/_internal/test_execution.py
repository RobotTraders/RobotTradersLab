from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from robottraderslab_core import Symbol
from robottraderslab_core.exchanges import Execution, OrderSide


@pytest.fixture
def execution() -> Execution:
    return Execution(
        execution_id="execution-1",
        order_id="order-1",
        symbol=Symbol.create("BTC/USDT:USDT"),
        side=OrderSide.BUY,
        price=91213.0,
        quantity=0.1,
        timestamp=datetime(2026, 4, 24, 3, 6, 40, tzinfo=timezone.utc),
    )


class TestExecutionId:
    def test_two_executions_of_one_order_are_distinguished_by_execution_id(
        self, execution
    ):
        other_piece = Execution(
            execution_id="execution-2",
            order_id=execution.order_id,
            symbol=execution.symbol,
            side=execution.side,
            price=execution.price,
            quantity=execution.quantity,
            timestamp=execution.timestamp,
        )

        assert other_piece.order_id == execution.order_id
        assert other_piece.execution_id != execution.execution_id


class TestUnstatedFigures:
    def test_a_venue_stating_no_profit_no_fee_and_no_kind_reports_none(self, execution):
        assert execution.realised_profit is None
        assert execution.fee is None
        assert execution.kind is None

    def test_an_order_placed_outside_the_strategy_reports_no_client_order_id(
        self, execution
    ):
        assert execution.client_order_id is None


class TestVenueOrder:
    def test_the_venues_numbering_orders_a_tie_whatever_the_ids(self, execution):
        booked_first = replace(execution, execution_id="b", sequence=9)
        booked_second = replace(execution, execution_id="a", sequence=10)

        ordered = sorted([booked_second, booked_first], key=lambda e: e.venue_order)

        assert ordered == [booked_first, booked_second]

    def test_a_numbered_execution_comes_ahead_of_an_unnumbered_one_at_its_time(
        self, execution
    ):
        numbered = replace(execution, execution_id="b", sequence=7)
        unnumbered = replace(execution, execution_id="a")

        ordered = sorted([unnumbered, numbered], key=lambda e: e.venue_order)

        assert ordered == [numbered, unnumbered]

    def test_unnumbered_executions_sharing_a_time_come_in_the_order_of_their_ids(
        self, execution
    ):
        first_id = replace(execution, execution_id="a")
        second_id = replace(execution, execution_id="b")

        ordered = sorted([second_id, first_id], key=lambda e: e.venue_order)

        assert ordered == [first_id, second_id]

    def test_an_earlier_execution_comes_first_whatever_its_number(self, execution):
        earlier = replace(
            execution, timestamp=execution.timestamp - timedelta(seconds=1), sequence=2
        )
        later = replace(execution, sequence=1)

        ordered = sorted([later, earlier], key=lambda e: e.venue_order)

        assert ordered == [earlier, later]
