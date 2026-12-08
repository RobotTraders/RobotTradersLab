import logging

from robottraderslab import Symbol
from robottraderslab.planner.ledger import Ledger
from robottraderslab.planner.sending import confirm_position
from robottraderslab_core.engine import to_step_count
from robottraderslab_core.exceptions import ExchangeRecoverableError

BTC = Symbol.create("BTC/USDT:USDT")
HELD = 2.0
NO_RETRY = (1, 0.0)


async def test_a_read_finding_the_count_confirms_it(account, venue, make_long_position):
    ledgers = {BTC: Ledger(to_step_count(HELD))}
    venue.get_open_positions.return_value = {BTC: make_long_position(BTC, HELD)}

    await confirm_position(account, BTC, ledgers, NO_RETRY)

    assert ledgers[BTC].is_confirmed


async def test_a_failed_read_is_warned_and_keeps_the_count_barring_plain_parts(
    account, venue, caplog
):
    ledgers = {BTC: Ledger(to_step_count(HELD))}
    venue.get_open_positions.side_effect = ExchangeRecoverableError("read refused")

    with caplog.at_level(logging.WARNING):
        await confirm_position(account, BTC, ledgers, NO_RETRY)

    assert not ledgers[BTC].is_stale
    assert ledgers[BTC].read_failed
    assert [record.levelname for record in caplog.records] == ["WARNING"]
