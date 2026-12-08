from robottraderslab import Symbol
from robottraderslab.planner.ledger import Ledger
from robottraderslab.planner.resting import sized_resting
from robottraderslab_core.engine import to_step_count
from robottraderslab_core.exchanges import OrderSide
from robottraderslab_core.futures import FuturesLimitOrderAction

BTC = Symbol.create("BTC/USDT:USDT")
STOP_PRICE = 95.0
LIMIT_PRICE = 94.0


def test_a_stop_limit_rests_whatever_limits_hold_back_the_position(
    account, requirements
):
    stop_limit = (
        account.long_exit(BTC, 1.0).limit(LIMIT_PRICE).trigger(STOP_PRICE).build()
    )
    ledger = Ledger(to_step_count(2.0))
    ledger.found_resting("1d-a", OrderSide.SELL, to_step_count(2.0))

    sized = sized_resting(account, stop_limit, {BTC: ledger}, frozenset())

    assert isinstance(sized, FuturesLimitOrderAction)
    assert sized.quantity == 1.0


def test_a_failed_read_rests_no_plain_part(account, requirements):
    exit_limit = (
        account.long_exit(BTC, 3.0, reduce_only=False).limit(LIMIT_PRICE).build()
    )
    ledger = Ledger(to_step_count(1.0))
    ledger.confirm(None)

    sized = sized_resting(account, exit_limit, {BTC: ledger}, frozenset())

    assert isinstance(sized, FuturesLimitOrderAction)
    assert sized.quantity == 1.0
    assert sized.reduce_only
