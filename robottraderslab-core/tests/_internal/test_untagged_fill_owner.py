import pytest

from robottraderslab_core.engine import passes_through_flat, untagged_fill_owner
from robottraderslab_core.exchanges import OrderType

LONG_ALPHA_SHORT_BETA = (("alpha", 3), ("beta", -1))
BOTH_LONG = (("alpha", 2), ("beta", 3))


class TestUntaggedFillOwner:
    def test_a_protection_short_of_flat_belongs_to_the_only_id_on_its_side(self):
        owner = untagged_fill_owner(
            LONG_ALPHA_SHORT_BETA, 2, -1, OrderType.STOP_LOSS, None
        )

        assert owner == "alpha"

    def test_the_only_id_on_its_side_holding_less_than_the_fill_does_not_own_it(
        self,
    ):
        owner = untagged_fill_owner(
            (("alpha", 5), ("beta", -1)), 4, 2, OrderType.TAKE_PROFIT, None
        )

        assert owner is None

    def test_a_protection_belongs_to_the_one_id_whose_exposure_it_equals(self):
        owner = untagged_fill_owner(BOTH_LONG, 5, -3, OrderType.TAKE_PROFIT, None)

        assert owner == "beta"

    def test_a_protection_two_exposures_equal_belongs_to_no_id(self):
        owner = untagged_fill_owner(
            (("alpha", 2), ("beta", 2)), 4, -2, OrderType.STOP_LOSS, None
        )

        assert owner is None

    def test_a_protection_no_exposure_equals_belongs_to_no_id(self):
        owner = untagged_fill_owner(BOTH_LONG, 5, -1, OrderType.STOP_LOSS, None)

        assert owner is None

    @pytest.mark.parametrize("signed_steps", [-3, -4])
    def test_a_protection_reaching_or_crossing_flat_belongs_to_no_id(
        self, signed_steps
    ):
        owner = untagged_fill_owner(
            (("A", 5), ("B", -2)), 3, signed_steps, OrderType.STOP_LOSS, None
        )

        assert owner is None

    @pytest.mark.parametrize(
        "kind", [OrderType.MARKET, OrderType.TRAILING_STOP, OrderType.LIQUIDATION, None]
    )
    def test_a_fill_of_any_other_kind_belongs_to_no_id(self, kind):
        owner = untagged_fill_owner(LONG_ALPHA_SHORT_BETA, 2, -1, kind, None)

        assert owner is None

    def test_a_bracket_protection_counts_as_untagged(self):
        owner = untagged_fill_owner(
            LONG_ALPHA_SHORT_BETA, 2, -1, OrderType.STOP_LOSS, "sl"
        )

        assert owner == "alpha"

    def test_a_protection_carrying_a_foreign_tag_belongs_to_no_id(self):
        owner = untagged_fill_owner(
            LONG_ALPHA_SHORT_BETA, 2, -1, OrderType.STOP_LOSS, "elsewhere"
        )

        assert owner is None


class TestPassesThroughFlat:
    @pytest.mark.parametrize(
        ("before", "after", "ends"),
        [
            (0, 5, False),
            (5, 2, False),
            (5, 0, True),
            (5, -1, True),
            (-3, 1, True),
            (-3, -1, False),
        ],
    )
    def test_a_fill_ends_the_position_it_reaches_or_crosses_flat_from(
        self, before, after, ends
    ):
        assert passes_through_flat(before, after) is ends
