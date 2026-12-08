from .instrument import Instrument
from .symbol import Symbol

_WHOLE_POSITION = 1.0


def closing_quantity(
    instrument: Instrument,
    symbol: Symbol,
    quantity: float,
    closing_ratio: float,
    *,
    price: float | None,
) -> float:
    """Return the quantity a close of that share of a position sends.

    The share is computed exactly, the ratio read as the fraction it stands for
    with denominators up to a million, then cut down to the venue's quantity
    step. A share whose remainder would be worth less than the venue's minimum order value
    closes the whole position instead, so that no close leaves a position too
    small to trade.

    Args:
        instrument: The trading rules the venue enforces on the symbol.
        symbol: The symbol the position is held on.
        quantity: The size of the position, in the base currency.
        closing_ratio: The share of the position to close, within (0, 1].
        price: The price the remainder's value is measured at, the position's
            average entry price for a close at market and the close's limit
            price for a resting one; None where none is known, which leaves
            the remainder unmeasured.

    Returns:
        The quantity itself at a ratio of 1, the share otherwise, or the
        quantity again when the remainder is worth less than the minimum.

    Raises:
        ExchangeRecoverableError: If the share is under one quantity step.
    """
    if closing_ratio == _WHOLE_POSITION:
        return quantity
    share = instrument.share_quantity(symbol, quantity, closing_ratio)
    minimum = instrument.minimum_order_value
    if minimum is None or price is None or (quantity - share) * price >= minimum:
        return share
    return quantity
