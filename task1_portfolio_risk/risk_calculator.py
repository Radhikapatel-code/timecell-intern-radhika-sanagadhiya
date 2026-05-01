"""
Task 01 - Portfolio Risk Calculator
Timecell.ai Summer Internship 2025 Technical Assessment

Computes key risk metrics for a portfolio of assets under crash scenarios.
Helps wealth managers assess whether a portfolio can survive severe downturns.
"""

import sys
import io
from typing import Any

# Ensure UTF-8 output on Windows terminals
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')


# ---------------------------------------------
# Core Function
# ---------------------------------------------

def compute_risk_metrics(portfolio: dict) -> dict[str, Any]:
    """
    Compute risk metrics for a given portfolio under a severe crash scenario.

    Args:
        portfolio: A dictionary containing:
            - total_value_inr (float): Total portfolio value in INR.
            - monthly_expenses_inr (float): Monthly living expenses in INR.
            - assets (list[dict]): Each asset has:
                - name (str)
                - allocation_pct (float): Percentage of portfolio (0-100).
                - expected_crash_pct (float): Expected crash drop (negative %).

    Returns:
        A dictionary with:
            - post_crash_value (float)
            - runway_months (float)
            - ruin_test (str): 'PASS' or 'FAIL'
            - largest_risk_asset (str)
            - concentration_warning (bool)
    """
    total_value = portfolio.get("total_value_inr", 0)
    monthly_expenses = portfolio.get("monthly_expenses_inr", 0)
    assets = portfolio.get("assets", [])

    # --- 1. Post-crash value ---
    post_crash_value = _compute_post_crash_value(total_value, assets)

    # --- 2. Runway months ---
    runway_months = _compute_runway_months(post_crash_value, monthly_expenses)

    # --- 3. Ruin test ---
    ruin_test = "PASS" if runway_months > 12 else "FAIL"

    # --- 4. Largest risk asset ---
    largest_risk_asset = _find_largest_risk_asset(assets)

    # --- 5. Concentration warning ---
    concentration_warning = _check_concentration(assets)

    return {
        "post_crash_value": round(post_crash_value, 2),
        "runway_months": round(runway_months, 2),
        "ruin_test": ruin_test,
        "largest_risk_asset": largest_risk_asset,
        "concentration_warning": concentration_warning,
    }


# ---------------------------------------------
# Bonus: Moderate Crash Scenario
# ---------------------------------------------

def compute_dual_scenario(portfolio: dict) -> dict[str, dict]:
    """
    Compute risk metrics for both severe and moderate crash scenarios.

    The moderate scenario applies 50% of each asset's expected crash magnitude.

    Returns:
        A dictionary with keys 'severe' and 'moderate', each containing
        the full risk metrics dictionary.
    """
    severe = compute_risk_metrics(portfolio)

    # Build a moderate portfolio: halve each asset's crash magnitude
    moderate_portfolio = {
        "total_value_inr": portfolio.get("total_value_inr", 0),
        "monthly_expenses_inr": portfolio.get("monthly_expenses_inr", 0),
        "assets": [
            {
                "name": asset["name"],
                "allocation_pct": asset["allocation_pct"],
                "expected_crash_pct": asset["expected_crash_pct"] * 0.5,
            }
            for asset in portfolio.get("assets", [])
        ],
    }
    moderate = compute_risk_metrics(moderate_portfolio)

    return {"severe": severe, "moderate": moderate}


# ---------------------------------------------
# Internal Helpers
# ---------------------------------------------

def _compute_post_crash_value(total_value: float, assets: list[dict]) -> float:
    """Sum up each asset's value after applying its crash percentage."""
    post_crash = 0.0
    for asset in assets:
        allocation_frac = asset["allocation_pct"] / 100
        crash_frac = asset["expected_crash_pct"] / 100  # negative value
        asset_value = total_value * allocation_frac
        post_crash += asset_value * (1 + crash_frac)
    return post_crash


def _compute_runway_months(post_crash_value: float, monthly_expenses: float) -> float:
    """Calculate how many months the post-crash portfolio can cover expenses."""
    if monthly_expenses <= 0:
        return float("inf") if post_crash_value > 0 else 0.0
    return post_crash_value / monthly_expenses


def _find_largest_risk_asset(assets: list[dict]) -> str:
    """
    Find the asset with the highest risk score.
    Risk score = allocation_pct * |expected_crash_pct|
    """
    if not assets:
        return "N/A"

    return max(
        assets,
        key=lambda a: a["allocation_pct"] * abs(a["expected_crash_pct"]),
    )["name"]


def _check_concentration(assets: list[dict]) -> bool:
    """Return True if any single asset exceeds 40% of the portfolio."""
    return any(asset["allocation_pct"] > 40 for asset in assets)


# ---------------------------------------------
# Bonus: CLI Bar Chart
# ---------------------------------------------

def print_allocation_chart(portfolio: dict, bar_width: int = 40) -> None:
    """
    Print a text-based horizontal bar chart of asset allocation.

    Uses block characters to visualise each asset's share of the portfolio.
    No external plotting libraries — pure Python.
    """
    assets = portfolio.get("assets", [])
    if not assets:
        print("  No assets to display.")
        return

    max_name_len = max(len(a["name"]) for a in assets)

    print()
    print("  Portfolio Allocation")
    print("  " + "-" * (max_name_len + bar_width + 12))

    for asset in assets:
        pct = asset["allocation_pct"]
        filled = int(round(pct / 100 * bar_width))
        empty = bar_width - filled
        bar = "#" * filled + "." * empty
        label = asset["name"].ljust(max_name_len)
        print(f"  {label}  |{bar}| {pct:5.1f}%")

    print("  " + "-" * (max_name_len + bar_width + 12))
    print()


# ---------------------------------------------
# Pretty Printing
# ---------------------------------------------

def _format_metrics_box(metrics: dict, scenario_label: str) -> list[str]:
    """Helper to format metrics into a list of fixed-width strings."""
    lines = []
    lines.append(f"+-----------------------------------------------+")
    lines.append(f"|  {scenario_label:<45}|")
    lines.append(f"+-----------------------------------------------+")
    
    pcv = metrics["post_crash_value"]
    lines.append(f"|  Post-Crash Value    :  INR {pcv:>13,.2f}  |")
    
    runway = metrics["runway_months"]
    runway_str = f"{runway:>12,.2f} mo" if runway != float("inf") else "       inf mo"
    lines.append(f"|  Runway              :  {runway_str:>17}  |")
    
    ruin = metrics["ruin_test"]
    ruin_icon = "[OK]" if ruin == "PASS" else "[!!]"
    lines.append(f"|  Ruin Test (>12 mo)  :  {ruin_icon} {ruin:<13}  |")
    
    lra = metrics["largest_risk_asset"]
    lines.append(f"|  Largest Risk Asset  :  {lra:<18}    |")
    
    cw = metrics["concentration_warning"]
    cw_icon = "[!!]" if cw else "[OK]"
    cw_text = "YES" if cw else "NO"
    lines.append(f"|  Concentration Warn  :  {cw_icon} {cw_text:<13}  |")
    
    lines.append(f"+-----------------------------------------------+")
    return lines

def print_metrics(metrics: dict, scenario_label: str = "Crash Scenario") -> None:
    """Print risk metrics in a clean, formatted layout."""
    lines = _format_metrics_box(metrics, scenario_label)
    print("\n" + "\n".join("  " + line for line in lines))


def print_dual_scenario(results: dict) -> None:
    """Print severe and moderate scenarios side by side horizontally."""
    print("\n" + "=" * 102)
    print("  DUAL SCENARIO ANALYSIS (Side-by-Side)")
    print("=" * 102)
    
    severe_lines = _format_metrics_box(results["severe"], "Severe Crash (100% magnitude)")
    moderate_lines = _format_metrics_box(results["moderate"], "Moderate Crash (50% magnitude)")
    
    for s_line, m_line in zip(severe_lines, moderate_lines):
        print(f"  {s_line}    {m_line}")


# ---------------------------------------------
# Main — Demo with example portfolio
# ---------------------------------------------

if __name__ == "__main__":
    # Example portfolio from the problem statement
    sample_portfolio = {
        "total_value_inr": 10_000_000,
        "monthly_expenses_inr": 80_000,
        "assets": [
            {"name": "BTC",     "allocation_pct": 30, "expected_crash_pct": -80},
            {"name": "NIFTY50", "allocation_pct": 40, "expected_crash_pct": -40},
            {"name": "GOLD",    "allocation_pct": 20, "expected_crash_pct": -15},
            {"name": "CASH",    "allocation_pct": 10, "expected_crash_pct":   0},
        ],
    }

    print("\n" + "=" * 52)
    print("  TIMECELL - PORTFOLIO RISK CALCULATOR")
    print("=" * 52)

    # Show allocation chart
    print_allocation_chart(sample_portfolio)

    # Core metrics
    metrics = compute_risk_metrics(sample_portfolio)
    print_metrics(metrics, "Severe Crash Scenario")

    # Dual scenario (bonus)
    dual = compute_dual_scenario(sample_portfolio)
    print_dual_scenario(dual)

    print()
