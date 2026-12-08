import pytest

from robottraderslab_core import Symbol
from robottraderslab_core._internal import Instrument, closing_quantity
from robottraderslab_core.exceptions import ExchangeRecoverableError

BTC_USDT = Symbol.create("BTC/USDT:USDT")
POSITION = 0.03
ENTRY_PRICE = 100.0


def test_the_whole_position_at_a_ratio_of_one():
    quantity = closing_quantity(_instrument(), BTC_USDT, 0.0312, 1.0, price=ENTRY_PRICE)

    assert quantity == 0.0312


@pytest.mark.parametrize(
    ("closing_ratio", "sent"), [(0.5, 0.01), (2 / 3, 0.02), (0.7, 0.02)]
)
def test_a_share_is_cut_down_to_the_quantity_step(closing_ratio, sent):
    quantity = closing_quantity(
        _instrument(), BTC_USDT, POSITION, closing_ratio, price=ENTRY_PRICE
    )

    assert quantity == sent


@pytest.mark.parametrize(
    ("position", "closing_ratio", "quantity_step", "sent"),
    [
        (0.1, 0.7, 0.01, 0.07),
        (0.35, 0.2, 0.01, 0.07),
        (0.3, 0.5, 1e-8, 0.15),
        (0.7, 0.7, 1e-8, 0.49),
        (3.0, 2 / 3, 1.0, 2.0),
        (3.0, 1 / 3, 1.0, 1.0),
        (9.0, 1 / 3, 1.0, 3.0),
        (0.3, 2 / 3, 1e-8, 0.2),
        (5e-05, 0.5, 1e-8, 2.5e-05),
        (0.3, 1e-05, 1e-8, 3e-06),
        (72540.0, 7 / 31, 10.0, 16380.0),
        (5457000.0, 1 / 3, 1000.0, 1819000.0),
        (91019205.27, 17 / 63, 0.01, 24560737.93),
        (90_000_000.0, 0.7, 1.0, 63_000_000.0),
        (30_000_000.0, 0.3, 1e-8, 9_000_000.0),
        (123456789.12345678, 0.25, 1e-8, 30864197.28086419),
        (1e12, 0.1, 1000.0, 1e11),
        (0.00012, 0.5, 1e-8, 6e-05),
    ],
)
def test_a_share_of_decimals_is_exact(position, closing_ratio, quantity_step, sent):
    quantity = closing_quantity(
        _instrument(quantity_step=quantity_step),
        BTC_USDT,
        position,
        closing_ratio,
        price=ENTRY_PRICE,
    )

    assert quantity == sent


@pytest.mark.parametrize(
    ("position", "closing_ratio", "quantity_step"),
    [
        (3.0, 2 / 3, 1.0),
        (3.0, 1 / 3, 1.0),
        (0.1, 0.7, 0.01),
        (72540.0, 7 / 31, 10.0),
        (91019205.27, 17 / 63, 0.01),
    ],
)
def test_a_share_is_never_more_than_the_position(
    position, closing_ratio, quantity_step
):
    quantity = closing_quantity(
        _instrument(quantity_step=quantity_step),
        BTC_USDT,
        position,
        closing_ratio,
        price=ENTRY_PRICE,
    )

    assert quantity <= position


def test_a_share_under_one_quantity_step():
    with pytest.raises(ExchangeRecoverableError, match="under one quantity step"):
        closing_quantity(_instrument(), BTC_USDT, POSITION, 0.1, price=ENTRY_PRICE)


def test_the_whole_position_when_the_remainder_is_worth_less_than_the_minimum():
    quantity = closing_quantity(
        _instrument(minimum_order_value=10.0),
        BTC_USDT,
        POSITION,
        0.5,
        price=ENTRY_PRICE,
    )

    assert quantity == POSITION


def test_the_share_when_the_remainder_is_worth_the_minimum():
    quantity = closing_quantity(
        _instrument(minimum_order_value=1.5),
        BTC_USDT,
        POSITION,
        0.5,
        price=ENTRY_PRICE,
    )

    assert quantity == 0.01


def test_a_remainder_with_no_price_is_not_measured():
    quantity = closing_quantity(
        _instrument(minimum_order_value=1e9), BTC_USDT, POSITION, 0.5, price=None
    )

    assert quantity == 0.01


def _instrument(
    minimum_order_value: float | None = None, quantity_step: float = 0.01
) -> Instrument:
    return Instrument(
        quantity_step=quantity_step,
        minimum_order_value=minimum_order_value,
        maximum_leverage=None,
        maximum_order_quantity=None,
        maximum_market_order_quantity=None,
    )
