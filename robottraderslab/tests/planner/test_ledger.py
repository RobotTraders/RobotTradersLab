import pytest

from robottraderslab.planner.ledger import Ledger
from robottraderslab_core.exchanges import OrderSide

BUY = OrderSide.BUY
SELL = OrderSide.SELL


@pytest.mark.parametrize(
    ("steps", "side", "closable"),
    [
        pytest.param(3, SELL, 3, id="a long closed by a sell"),
        pytest.param(3, BUY, 0, id="a long grown by a buy"),
        pytest.param(-2, BUY, 2, id="a short closed by a buy"),
        pytest.param(-2, SELL, 0, id="a short grown by a sell"),
        pytest.param(0, SELL, 0, id="flat"),
    ],
)
def test_what_an_order_on_a_side_reduces(steps, side, closable):
    ledger = Ledger(steps)

    assert ledger.closable(side) == closable


def test_an_unread_position_vouches_for_nothing():
    ledger = Ledger(None)

    assert ledger.closable(SELL) == 0
    assert ledger.is_unread
    assert not ledger.is_exact


def test_an_answer_unknown_counts_its_worst_bound():
    ledger = Ledger(3)

    ledger.widen(SELL, 2)

    assert ledger.closable(SELL) == 1
    assert not ledger.is_exact


def test_an_unknown_buy_leaves_what_a_sell_reduces():
    ledger = Ledger(3)

    ledger.widen(BUY, 2)

    assert ledger.closable(SELL) == 3


@pytest.mark.parametrize(
    ("widened", "side", "reducible"),
    [
        pytest.param((BUY, 3), SELL, 3, id="a buy of unknown fill, a sell"),
        pytest.param((SELL, 3), BUY, 3, id="a sell of unknown fill, a buy"),
        pytest.param((BUY, 3), BUY, 0, id="a buy of unknown fill, another buy"),
    ],
)
def test_an_answer_unknown_reduces_what_it_leaves_once_filled_whole(
    widened, side, reducible
):
    ledger = Ledger(0)

    ledger.widen(*widened)

    assert ledger.closable_if_filled(side) == reducible


def test_a_fill_counted_after_an_answer_unknown_moves_its_filled_bound():
    ledger = Ledger(0)
    ledger.widen(BUY, 3)

    ledger.move(SELL, 2)

    assert ledger.closable_if_filled(SELL) == 1


def test_a_stale_ledger_reduces_nothing_once_filled():
    ledger = Ledger(3)

    ledger.mark_stale()

    assert ledger.closable_if_filled(SELL) == 0


def test_an_unread_ledger_reduces_nothing_once_filled():
    ledger = Ledger(None)

    ledger.move(BUY, 2)

    assert ledger.closable_if_filled(SELL) == 0


def test_a_fill_moves_the_count():
    ledger = Ledger(1)

    ledger.move(BUY, 2)

    assert ledger.closable(SELL) == 3
    assert ledger.is_exact


def test_a_stale_ledger_closes_nothing():
    ledger = Ledger(3)

    ledger.mark_stale()

    assert ledger.closable(SELL) == 0
    assert ledger.is_stale


def test_a_read_equal_to_the_count_confirms_it():
    ledger = Ledger(2)

    ledger.confirm(2)

    assert ledger.is_confirmed
    assert not ledger.is_stale


def test_a_read_that_differs_from_the_count_leaves_it_stale():
    ledger = Ledger(2)

    ledger.confirm(1)

    assert ledger.is_stale
    assert not ledger.is_confirmed


def test_a_failed_read_keeps_the_count_and_marks_it():
    ledger = Ledger(2)

    ledger.confirm(None)

    assert ledger.is_exact
    assert ledger.read_failed
    assert not ledger.is_confirmed
    assert ledger.closable(SELL) == 2


def test_an_answer_that_never_came_sizes_on_every_outcome_and_asks_no_read():
    ledger = Ledger(0)

    ledger.widen_unanswered(BUY, 3)

    assert ledger.closable_if_filled(SELL) == 0
    assert not ledger.is_resolvable


def test_an_answer_that_never_came_beside_an_unread_fill_sizes_on_every_outcome():
    ledger = Ledger(0)
    ledger.widen(BUY, 2)

    ledger.widen_unanswered(BUY, 1)

    assert ledger.closable_if_filled(SELL) == 0


def test_a_copy_keeps_an_answer_that_never_came():
    ledger = Ledger(0)
    ledger.widen_unanswered(BUY, 3)

    copied = ledger.copy()

    assert not copied.is_resolvable


def test_a_read_within_a_range_sets_the_count():
    ledger = Ledger(2)
    ledger.widen(BUY, 1)

    ledger.confirm(2)

    assert ledger.is_exact
    assert ledger.is_confirmed
    assert ledger.closable_if_filled(SELL) == 2


def test_a_read_outside_a_range_leaves_it_stale():
    ledger = Ledger(2)
    ledger.widen(BUY, 1)

    ledger.confirm(4)

    assert ledger.is_stale


def test_a_failed_read_leaves_a_range_reducing_what_every_outcome_leaves():
    ledger = Ledger(2)
    ledger.widen(BUY, 3)

    ledger.confirm(None)

    assert not ledger.is_stale
    assert not ledger.is_resolvable
    assert ledger.closable_if_filled(SELL) == 2


def test_an_answer_unknown_after_a_read_asks_for_another():
    ledger = Ledger(2)
    ledger.confirm(2)

    ledger.widen(SELL, 1)

    assert not ledger.is_confirmed
    assert ledger.is_resolvable


def test_a_copy_moves_apart():
    ledger = Ledger(2)

    copied = ledger.copy()
    copied.move(SELL, 2)
    copied.rest("a", SELL, 1)

    assert ledger.closable(SELL) == 2
    assert copied.closable(SELL) == 0
    assert not ledger.holds_resting_limits


def test_a_copy_keeps_what_the_answers_unknown_leave_once_filled():
    ledger = Ledger(0)
    ledger.widen(BUY, 3)

    copied = ledger.copy()

    assert copied.closable_if_filled(SELL) == 3


def test_a_copy_keeps_the_marks():
    ledger = Ledger(2)
    ledger.mark_stale()

    copied = ledger.copy()

    assert copied.is_stale


def test_resting_limits_cover_their_side():
    ledger = Ledger(3)

    ledger.found_resting("a", SELL, 1)
    ledger.rest("b", SELL, 1)
    ledger.rest("c", BUY, 4)

    assert ledger.covered(SELL) == 2
    assert ledger.holds_resting_limits


def test_a_cancel_of_a_tag_releases_its_limits_alone():
    ledger = Ledger(3)
    ledger.found_resting("a", SELL, 1)
    ledger.found_resting("b", SELL, 1)

    ledger.release("a")

    assert ledger.covered(SELL) == 1


def test_a_cancel_of_every_order_releases_every_limit_found():
    ledger = Ledger(3)
    ledger.found_resting("a", SELL, 1)

    ledger.release(None)

    assert not ledger.holds_resting_limits


def test_a_cancel_leaves_the_limits_rested_this_cycle_counted():
    ledger = Ledger(3)
    ledger.rest("a", SELL, 1)

    ledger.release("a")

    assert ledger.covered(SELL) == 1


def test_the_limits_the_venue_did_not_take_are_forgotten():
    ledger = Ledger(3)
    ledger.rest("a", SELL, 1)
    count = ledger.rested_count()
    ledger.rest("b", SELL, 1)

    ledger.forget_rested_since(count)

    assert ledger.covered(SELL) == 1
