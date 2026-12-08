from decimal import Decimal
from fractions import Fraction

STEPS_PER_UNIT = 100_000_000
_RATIO_DENOMINATOR_LIMIT = 10**6

type StepCount = int


def to_step_count(quantity: float) -> StepCount:
    """A quantity a venue or the simulator reported is a whole number of steps
    and comes back as exactly that count.
    """
    return round(quantity * STEPS_PER_UNIT)


def to_quantity(steps: StepCount) -> float:
    """What leaves the engine is a quantity a venue can fill."""
    return steps / STEPS_PER_UNIT


def exact_share(quantity: float, closing_ratio: float) -> Fraction:
    """Return the share of a quantity that a ratio stands for, exactly.

    The quantity is read as the decimal it prints, and the ratio as the
    fraction it stands for, the nearest one with a denominator up to a
    million: a ratio written `2/3` is two thirds and `0.7` is seven tenths, so
    the product carries no float error.
    """
    return Fraction(Decimal(repr(quantity))) * Fraction(
        closing_ratio
    ).limit_denominator(_RATIO_DENOMINATOR_LIMIT)
