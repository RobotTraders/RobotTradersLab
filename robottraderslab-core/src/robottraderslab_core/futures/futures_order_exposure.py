def order_closes_exposure(*, is_exit: bool, reduce_only: bool) -> bool:
    """Whether an order is booked as an exit or is reduce-only.

    Args:
        is_exit: Whether the order is booked as an exit.
        reduce_only: Whether the order can only reduce a position.

    Returns:
        True for an order that closes exposure, whichever of the two says so.
    """
    return is_exit or reduce_only


def order_opens_exposure(*, is_exit: bool, reduce_only: bool) -> bool:
    """Whether an order opens or grows exposure and is no exit.

    Args:
        is_exit: Whether the order is booked as an exit.
        reduce_only: Whether the order can only reduce a position.

    Returns:
        True for an order that neither is booked as an exit nor is reduce-only.
    """
    return not order_closes_exposure(is_exit=is_exit, reduce_only=reduce_only)
