from robottraderslab_core.engine import StepCount
from robottraderslab_core.exchanges import OrderSide

type Count = tuple[StepCount, StepCount, StepCount, bool, bool, bool, bool]


class Ledger:
    """What the venue holds on one symbol of one account during one cycle, in signed steps.

    It starts from the cycle's snapshot and moves with each answer: a range
    from its lowest to its highest possible position while an answer is
    unknown, beside the position the unknown answers leave once each filled
    whole, and stale once the venue answered something the count cannot
    explain, after which it vouches for no position at all. An order whose
    answer never came may still land, so a range it widened is not one a
    read may set (`is_resolvable`) and is sized on what every outcome
    leaves, as is a range whose read failed. It also counts
    the reduce-only limits resting on the symbol, which hold back part of
    the position on the venues that lock it under them.
    """

    def __init__(self, steps: StepCount | None) -> None:
        """Start from the snapshot's position, or from none when no read gave one.

        Args:
            steps: The signed position the snapshot or a read reported; None
                when the position could not be read, so each exit goes out
                reduce-only as booked and the venue judges it.
        """
        self._lowest = 0 if steps is None else steps
        self._highest = self._lowest
        self._filled = self._lowest
        self._unread = steps is None
        self._stale = False
        self._confirmed = False
        self._read_failed = False
        self._in_flight = False
        self._found: list[tuple[str | None, OrderSide, StepCount]] = []
        self._rested: list[tuple[str | None, OrderSide, StepCount]] = []
        self._triggers: list[tuple[OrderSide, StepCount]] = []

    @property
    def holds_resting_limits(self) -> bool:
        """Whether a reduce-only limit rests on the symbol."""
        return bool(self._found or self._rested)

    @property
    def is_confirmed(self) -> bool:
        """Whether a read made during the cycle found the position the count holds."""
        return self._confirmed

    @property
    def is_exact(self) -> bool:
        """Whether the position is known to the step."""
        return not (self._unread or self._stale) and self._lowest == self._highest

    @property
    def is_range(self) -> bool:
        """Whether the ledger vouches for a position known only between two bounds, an answer being unknown."""
        return not (self._unread or self._stale) and self._lowest != self._highest

    @property
    def is_resolvable(self) -> bool:
        """Whether a read of the position may still set a range exactly: it is a range, no read of it failed and no order counted in it may still land."""
        return self.is_range and not (self._read_failed or self._in_flight)

    @property
    def read_failed(self) -> bool:
        """Whether a read of the position the ledger counts failed this cycle, which bars every plain exit part of the symbol."""
        return self._read_failed

    @property
    def is_stale(self) -> bool:
        """Whether the venue answered something the count cannot explain."""
        return self._stale

    @property
    def is_unread(self) -> bool:
        """Whether the cycle started with no position read for the symbol."""
        return self._unread

    def closable(self, side: OrderSide) -> StepCount:
        """Return the steps an order on `side` reduces whatever the unknown answers were.

        Returns:
            0 on a stale or an unread ledger, which vouches for no position.
        """
        if self._unread or self._stale:
            return 0
        if side is OrderSide.SELL:
            return max(0, self._lowest)
        return max(0, -self._highest)

    def closable_if_filled(self, side: OrderSide) -> StepCount:
        """Return the steps an order on `side` reduces if every unknown answer filled whole.

        A reduce-only order of that size is never refused for margin and
        opens no position; the venue judges it. While an order counted in
        the range may still land, or once a read of the position failed,
        what every outcome leaves.

        Returns:
            0 on a stale or an unread ledger, which vouches for no position.
        """
        if self._in_flight or self._read_failed:
            return self.closable(side)
        if self._unread or self._stale:
            return 0
        if side is OrderSide.SELL:
            return max(0, self._filled)
        return max(0, -self._filled)

    def confirm(self, steps: StepCount | None) -> None:
        """Hold the count to a read of the venue's position: a read within the count's bounds sets it exactly, one outside them leaves it stale.

        A failed read leaves the count as it is, never to be read again
        this cycle, and bars every plain exit part of the symbol.

        Args:
            steps: The signed position the read found; None when the read
                failed.
        """
        if steps is None and not (self._unread or self._stale):
            self._read_failed = True
            return
        if (
            steps is None
            or self._unread
            or self._stale
            or not self._lowest <= steps <= self._highest
        ):
            self._stale = True
            return
        self._lowest = self._highest = self._filled = steps
        self._confirmed = True

    def count(self) -> Count:
        """Return the count as its lowest, highest and filled positions and whether it is unread, stale, read in vain this cycle or widened by an order whose answer never came."""
        return (
            self._lowest,
            self._highest,
            self._filled,
            self._unread,
            self._stale,
            self._read_failed,
            self._in_flight,
        )

    def copy(self) -> "Ledger":
        """Return a ledger holding the same count, which moves apart from this one."""
        copied = Ledger(None)
        copied._lowest = self._lowest
        copied._highest = self._highest
        copied._filled = self._filled
        copied._unread = self._unread
        copied._stale = self._stale
        copied._confirmed = self._confirmed
        copied._read_failed = self._read_failed
        copied._in_flight = self._in_flight
        copied._found = list(self._found)
        copied._rested = list(self._rested)
        copied._triggers = list(self._triggers)
        return copied

    def covered(self, side: OrderSide) -> StepCount:
        """Return the steps the reduce-only limits resting on `side` hold back."""
        return sum(
            steps
            for _, rested, steps in (*self._found, *self._rested)
            if rested is side
        )

    def held_resting(self, side: OrderSide) -> StepCount:
        """Return the steps every reduce-only exit resting on `side` holds, the limits found or rested and the triggers rested this cycle."""
        return self.covered(side) + sum(
            steps for held, steps in self._triggers if held is side
        )

    def forget_rested_since(self, count: int) -> None:
        """Forget the limits counted as rested this cycle beyond the first `count`, which the venue did not take."""
        del self._rested[count:]

    def found_resting(self, tag: str | None, side: OrderSide, steps: StepCount) -> None:
        """Count a reduce-only limit the cycle's snapshot found resting on `side` under `tag`."""
        self._found.append((tag, side, steps))

    def mark_stale(self) -> None:
        """Vouch for no position from now on, since the venue's moved outside the count."""
        self._stale = True

    def move(self, side: OrderSide, steps: StepCount) -> None:
        """Count an order on `side` known to have filled `steps`."""
        signed = steps if side is OrderSide.BUY else -steps
        self._lowest += signed
        self._highest += signed
        self._filled += signed

    def release(self, tag: str | None) -> None:
        """Forget the reduce-only limits the snapshot found resting that a cancel reached.

        The limits counted as rested this cycle stay counted, so what rests
        is never counted short.

        Args:
            tag: The tag the cancel was scoped to; None for a cancel of every
                order of the symbol.
        """
        self._found = [
            found for found in self._found if tag is not None and found[0] != tag
        ]

    def rest(self, tag: str | None, side: OrderSide, steps: StepCount) -> None:
        """Count a reduce-only limit the cycle rests on `side` under `tag`."""
        self._rested.append((tag, side, steps))

    def rest_trigger(self, side: OrderSide, steps: StepCount) -> None:
        """Count a reduce-only trigger exit the cycle rests on `side`."""
        self._triggers.append((side, steps))

    def rested_count(self) -> int:
        """Return how many limits are counted as rested this cycle."""
        return len(self._rested)

    def widen(self, side: OrderSide, steps: StepCount) -> None:
        """Count an order on `side` that may fill anything from nothing to `steps`; a read made before it confirms the count no more."""
        self._confirmed = False
        if side is OrderSide.BUY:
            self._highest += steps
            self._filled += steps
        else:
            self._lowest -= steps
            self._filled -= steps

    def widen_unanswered(self, side: OrderSide, steps: StepCount) -> None:
        """Count an order on `side` whose answer never came, which may still land anything from nothing to `steps`."""
        self.widen(side, steps)
        self._in_flight = True
