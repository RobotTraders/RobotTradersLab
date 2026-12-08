import asyncio
from dataclasses import dataclass, field
from decimal import Decimal

from .account_requirements import AccountRequirements
from .exceptions import ExchangeRecoverableError
from .quantity import exact_share
from .symbol import Symbol
from .trading_status import Closure


@dataclass(frozen=True, kw_only=True, slots=True)
class Instrument:
    """The trading rules a venue enforces on a symbol.

    Attributes:
        quantity_step: Quantity increment an order is a whole multiple of.
        minimum_order_value: Smallest order value, in the symbol's quote
            currency, the venue accepts; `None` where none is stated.
        maximum_leverage: `None` where the venue states none.
        maximum_order_quantity: Largest quantity one limit order may carry;
            `None` where the venue states none.
        maximum_market_order_quantity: Largest quantity one market order may
            carry; `None` where the venue states none.
        closure: How the venue closes the symbol; `None` where the symbol is
            open, which is every symbol of a venue that publishes no status.
    """

    quantity_step: float
    minimum_order_value: float | None
    maximum_leverage: float | None
    maximum_order_quantity: float | None
    maximum_market_order_quantity: float | None
    closure: Closure | None = None
    _step_numerator: int = field(init=False, repr=False, compare=False)
    _step_denominator: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        numerator, denominator = Decimal(repr(self.quantity_step)).as_integer_ratio()
        object.__setattr__(self, "_step_numerator", numerator)
        object.__setattr__(self, "_step_denominator", denominator)

    def order_quantity(
        self,
        symbol: Symbol,
        quantity: float,
        *,
        price: float | None,
        reduce_only: bool,
    ) -> float:
        """Return the quantity cut down to a whole number of steps, never up.

        It comes back as the exact decimal those steps spell, so a venue
        formatting it to its own precision drops none.

        A reduce-only order is held to the step alone, since it is the order
        that closes a position the market has moved under the minimum order
        value.

        Args:
            price: The price the order's value is measured at for the minimum
                order value.

        Raises:
            ExchangeRecoverableError: If the quantity is under one step, or an
                order that may grow the position is worth less than the
                minimum order value at the price.
        """
        numerator = self._step_numerator
        denominator = self._step_denominator
        steps = round(quantity * denominator / numerator)
        tradable = steps * numerator / denominator
        if tradable > quantity:
            steps -= 1
            tradable = steps * numerator / denominator
        if steps <= 0:
            raise self._under_one_step(symbol, quantity)
        if (
            not reduce_only
            and price is not None
            and self.minimum_order_value is not None
            and tradable * price < self.minimum_order_value
        ):
            raise ExchangeRecoverableError(
                f"Order of {tradable:g} {symbol} at {price:g} is worth "
                f"{tradable * price:g}, under the minimum order value of "
                f"{self.minimum_order_value:g}"
            )
        return tradable

    def share_quantity(
        self, symbol: Symbol, quantity: float, closing_ratio: float
    ) -> float:
        """Return a share of a quantity cut down to a whole number of steps.

        The ratio is read as the fraction it stands for, with denominators up
        to a million, and the quantity as the decimal it prints, so a ratio
        written `2/3` is two thirds and 0.7 of 0.1 is 0.07 and not the float
        0.06999999999999999. It comes back as the exact decimal the steps
        spell, as `order_quantity` returns it, and is held to the step alone.

        Args:
            symbol: The symbol the quantity is held on.
            quantity: The quantity to take a share of.
            closing_ratio: The share, as a fraction of the quantity.

        Raises:
            ExchangeRecoverableError: If the share is under one quantity step.
        """
        share = exact_share(quantity, closing_ratio)
        steps = (share * self._step_denominator) // self._step_numerator
        if steps <= 0:
            raise self._under_one_step(symbol, float(share))
        return steps * self._step_numerator / self._step_denominator

    def _under_one_step(
        self, symbol: Symbol, quantity: float
    ) -> ExchangeRecoverableError:
        return ExchangeRecoverableError(
            f"Order quantity {quantity} of {symbol} is under one quantity "
            f"step of {self.quantity_step:g}"
        )


async def read_instruments(requirements: AccountRequirements) -> None:
    """Run once the strategy has declared its accounts, before it books.

    Each account then holds the trading rules of every symbol it declared, and
    every order it builds is held to them.
    """
    await asyncio.gather(
        *(
            requirement.account._read_instruments(requirement.symbols)
            for requirement in requirements._get_all()
        )
    )
