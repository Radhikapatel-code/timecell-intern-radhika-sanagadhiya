"""
Unit tests for the Portfolio Risk Calculator.

Covers: standard case, edge cases (zero expenses, 100% cash, empty portfolio,
zero allocation, high concentration, total crash), and the dual-scenario bonus.
"""

import math
import unittest
from risk_calculator import compute_risk_metrics, compute_dual_scenario


class TestComputeRiskMetrics(unittest.TestCase):
    """Tests for the core compute_risk_metrics function."""

    # ─── Standard case from the problem statement ───

    def test_standard_portfolio(self):
        """The exact example from the PDF should produce known values."""
        portfolio = {
            "total_value_inr": 10_000_000,
            "monthly_expenses_inr": 80_000,
            "assets": [
                {"name": "BTC",     "allocation_pct": 30, "expected_crash_pct": -80},
                {"name": "NIFTY50", "allocation_pct": 40, "expected_crash_pct": -40},
                {"name": "GOLD",    "allocation_pct": 20, "expected_crash_pct": -15},
                {"name": "CASH",    "allocation_pct": 10, "expected_crash_pct":   0},
            ],
        }
        result = compute_risk_metrics(portfolio)

        self.assertAlmostEqual(result["post_crash_value"], 5_700_000.0, places=2)
        self.assertAlmostEqual(result["runway_months"], 71.25, places=2)
        self.assertEqual(result["ruin_test"], "PASS")
        self.assertEqual(result["largest_risk_asset"], "BTC")
        self.assertFalse(result["concentration_warning"])

    # ─── Edge case: 100% cash portfolio ───

    def test_all_cash_portfolio(self):
        """100% cash should survive any crash unscathed."""
        portfolio = {
            "total_value_inr": 5_000_000,
            "monthly_expenses_inr": 100_000,
            "assets": [
                {"name": "CASH", "allocation_pct": 100, "expected_crash_pct": 0},
            ],
        }
        result = compute_risk_metrics(portfolio)

        self.assertAlmostEqual(result["post_crash_value"], 5_000_000.0)
        self.assertAlmostEqual(result["runway_months"], 50.0)
        self.assertEqual(result["ruin_test"], "PASS")
        self.assertEqual(result["largest_risk_asset"], "CASH")
        # 100 > 40, so concentration warning should trigger
        self.assertTrue(result["concentration_warning"])

    # ─── Edge case: zero monthly expenses ───

    def test_zero_expenses(self):
        """Zero expenses should produce infinite runway (no spending)."""
        portfolio = {
            "total_value_inr": 1_000_000,
            "monthly_expenses_inr": 0,
            "assets": [
                {"name": "GOLD", "allocation_pct": 100, "expected_crash_pct": -15},
            ],
        }
        result = compute_risk_metrics(portfolio)

        self.assertEqual(result["runway_months"], float("inf"))
        self.assertEqual(result["ruin_test"], "PASS")

    # ─── Edge case: empty assets list ───

    def test_empty_assets(self):
        """Empty portfolio should have zero value, zero runway, FAIL."""
        portfolio = {
            "total_value_inr": 10_000_000,
            "monthly_expenses_inr": 80_000,
            "assets": [],
        }
        result = compute_risk_metrics(portfolio)

        self.assertAlmostEqual(result["post_crash_value"], 0.0)
        self.assertAlmostEqual(result["runway_months"], 0.0)
        self.assertEqual(result["ruin_test"], "FAIL")
        self.assertEqual(result["largest_risk_asset"], "N/A")
        self.assertFalse(result["concentration_warning"])

    # ─── Edge case: asset with zero allocation ───

    def test_zero_allocation_asset(self):
        """An asset with 0% allocation should contribute nothing."""
        portfolio = {
            "total_value_inr": 1_000_000,
            "monthly_expenses_inr": 50_000,
            "assets": [
                {"name": "BTC",  "allocation_pct": 0,   "expected_crash_pct": -80},
                {"name": "CASH", "allocation_pct": 100,  "expected_crash_pct":   0},
            ],
        }
        result = compute_risk_metrics(portfolio)

        # BTC has 0% allocation, so it contributes nothing
        self.assertAlmostEqual(result["post_crash_value"], 1_000_000.0)
        self.assertEqual(result["runway_months"], 20.0)

    # ─── Edge case: total crash (everything goes to zero) ───

    def test_total_crash(self):
        """If everything crashes 100%, portfolio value = 0, ruin test = FAIL."""
        portfolio = {
            "total_value_inr": 10_000_000,
            "monthly_expenses_inr": 80_000,
            "assets": [
                {"name": "CRYPTO_A", "allocation_pct": 50, "expected_crash_pct": -100},
                {"name": "CRYPTO_B", "allocation_pct": 50, "expected_crash_pct": -100},
            ],
        }
        result = compute_risk_metrics(portfolio)

        self.assertAlmostEqual(result["post_crash_value"], 0.0)
        self.assertAlmostEqual(result["runway_months"], 0.0)
        self.assertEqual(result["ruin_test"], "FAIL")
        self.assertTrue(result["concentration_warning"])  # 50 > 40

    # ─── Edge case: exactly 40% allocation (boundary) ───

    def test_concentration_boundary_40_percent(self):
        """Exactly 40% should NOT trigger the warning (> 40, not >=)."""
        portfolio = {
            "total_value_inr": 1_000_000,
            "monthly_expenses_inr": 50_000,
            "assets": [
                {"name": "A", "allocation_pct": 40, "expected_crash_pct": -20},
                {"name": "B", "allocation_pct": 30, "expected_crash_pct": -10},
                {"name": "C", "allocation_pct": 30, "expected_crash_pct": -5},
            ],
        }
        result = compute_risk_metrics(portfolio)
        self.assertFalse(result["concentration_warning"])

    # ─── Edge case: exactly 12 months runway ───

    def test_runway_exactly_12_months(self):
        """Exactly 12 months should FAIL (must be > 12, not >=)."""
        portfolio = {
            "total_value_inr": 960_000,
            "monthly_expenses_inr": 80_000,  # 960k / 80k = 12.0 exactly
            "assets": [
                {"name": "CASH", "allocation_pct": 100, "expected_crash_pct": 0},
            ],
        }
        result = compute_risk_metrics(portfolio)

        self.assertAlmostEqual(result["runway_months"], 12.0)
        self.assertEqual(result["ruin_test"], "FAIL")

    # ─── Edge case: missing keys with defaults ───

    def test_missing_keys_defaults(self):
        """Missing top-level keys should default gracefully."""
        portfolio = {}
        result = compute_risk_metrics(portfolio)

        self.assertAlmostEqual(result["post_crash_value"], 0.0)
        self.assertEqual(result["largest_risk_asset"], "N/A")
        self.assertFalse(result["concentration_warning"])


class TestDualScenario(unittest.TestCase):
    """Tests for the bonus dual-scenario function."""

    def test_moderate_crash_is_less_severe(self):
        """Moderate scenario should always leave more value than severe."""
        portfolio = {
            "total_value_inr": 10_000_000,
            "monthly_expenses_inr": 80_000,
            "assets": [
                {"name": "BTC",     "allocation_pct": 30, "expected_crash_pct": -80},
                {"name": "NIFTY50", "allocation_pct": 40, "expected_crash_pct": -40},
                {"name": "GOLD",    "allocation_pct": 20, "expected_crash_pct": -15},
                {"name": "CASH",    "allocation_pct": 10, "expected_crash_pct":   0},
            ],
        }
        results = compute_dual_scenario(portfolio)

        severe_val = results["severe"]["post_crash_value"]
        moderate_val = results["moderate"]["post_crash_value"]

        self.assertGreater(moderate_val, severe_val)
        self.assertGreater(results["moderate"]["runway_months"],
                           results["severe"]["runway_months"])

    def test_moderate_crash_values(self):
        """Verify moderate crash applies 50% of each asset's crash magnitude."""
        portfolio = {
            "total_value_inr": 10_000_000,
            "monthly_expenses_inr": 80_000,
            "assets": [
                {"name": "BTC",     "allocation_pct": 30, "expected_crash_pct": -80},
                {"name": "NIFTY50", "allocation_pct": 40, "expected_crash_pct": -40},
                {"name": "GOLD",    "allocation_pct": 20, "expected_crash_pct": -15},
                {"name": "CASH",    "allocation_pct": 10, "expected_crash_pct":   0},
            ],
        }
        results = compute_dual_scenario(portfolio)

        # Moderate: BTC -40%, NIFTY50 -20%, GOLD -7.5%, CASH 0%
        # BTC:     3_000_000 * 0.60 = 1_800_000
        # NIFTY50: 4_000_000 * 0.80 = 3_200_000
        # GOLD:    2_000_000 * 0.925 = 1_850_000
        # CASH:    1_000_000 * 1.00  = 1_000_000
        # Total = 7_850_000
        expected_moderate = 7_850_000.0
        self.assertAlmostEqual(results["moderate"]["post_crash_value"],
                               expected_moderate, places=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
