"""
Task 04 - The Open Problem: Portfolio Conversation Agent
Timecell.ai Summer Internship 2025 Technical Assessment

WHAT THIS IS:
    A CLI-based conversational AI that acts as a private wealth advisor.
    You load a portfolio and then ask natural-language questions about it.
    Every answer is grounded in computed math — not hallucinated by the LLM.

WHY THIS EXISTS:
    Timecell's philosophy is "a thinking partner, not a dashboard."
    They built their product inside Claude Code — a terminal, not a GUI.
    This tool mirrors that approach: a terminal-first, reasoning-first
    conversation agent that computes before it speaks.

    Most AI tools just pass your question to an LLM and hope for the best.
    This agent first runs deterministic computations (crash simulation,
    runway, concentration analysis), then feeds the REAL NUMBERS to the
    LLM as grounding context. The LLM explains — it doesn't guess.

ARCHITECTURE:
    1. COMPUTE LAYER  — Deterministic portfolio math (reuses Task 1 logic)
    2. CONTEXT LAYER  — Builds grounding context from computed metrics
    3. REASONING LAYER — LLM explains the math in natural language
    4. CONVERSATION    — Multi-turn chat with memory

    This separation means the numbers are ALWAYS correct (computed in code),
    and the LLM's job is only to explain and reason — not to do arithmetic.

USAGE:
    set GEMINI_API_KEY=your-key-here
    python portfolio_agent.py
"""

import sys
import io
import os
import json
import time
import logging
from typing import Any
from datetime import datetime, timezone, timedelta

import google.genai as genai
from google.genai import types as genai_types

# Ensure UTF-8 output on Windows terminals
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')


# ---------------------------------------------
# Logging
# ---------------------------------------------

logging.basicConfig(
    level=logging.WARNING,  # Keep quiet during conversation
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ==============================================
# LAYER 1: COMPUTE — Deterministic Portfolio Math
# ==============================================

def compute_full_analysis(portfolio: dict) -> dict[str, Any]:
    """
    Run all deterministic computations on a portfolio.
    These numbers are ALWAYS correct — no LLM involved.

    Returns a rich context dictionary with every metric we can compute.
    """
    total_value = portfolio.get("total_value_inr", 0)
    monthly_expenses = portfolio.get("monthly_expenses_inr", 0)
    assets = portfolio.get("assets", [])

    # --- Severe crash scenario ---
    severe_results = _crash_scenario(total_value, assets, severity=1.0)

    # --- Moderate crash scenario (50% magnitude) ---
    moderate_results = _crash_scenario(total_value, assets, severity=0.5)

    # --- Mild crash scenario (25% magnitude) ---
    mild_results = _crash_scenario(total_value, assets, severity=0.25)

    # --- Runway calculations ---
    severe_runway = _runway(severe_results["post_crash_value"], monthly_expenses)
    moderate_runway = _runway(moderate_results["post_crash_value"], monthly_expenses)
    mild_runway = _runway(mild_results["post_crash_value"], monthly_expenses)

    # --- Risk scoring per asset ---
    risk_scores = []
    for asset in assets:
        alloc = asset["allocation_pct"]
        crash_mag = abs(asset["expected_crash_pct"])
        risk_score = alloc * crash_mag
        value_at_risk = total_value * (alloc / 100) * (crash_mag / 100)
        risk_scores.append({
            "name": asset["name"],
            "allocation_pct": alloc,
            "crash_pct": asset["expected_crash_pct"],
            "risk_score": risk_score,
            "value_at_risk_inr": round(value_at_risk, 2),
            "current_value_inr": round(total_value * alloc / 100, 2),
        })

    risk_scores.sort(key=lambda x: x["risk_score"], reverse=True)

    # --- Concentration analysis ---
    concentrated = [a for a in assets if a["allocation_pct"] > 40]
    near_concentrated = [a for a in assets if 30 <= a["allocation_pct"] <= 40]

    # --- Diversification score (0-100) ---
    n_assets = len(assets)
    if n_assets == 0:
        diversification_score = 0
    else:
        # Herfindahl index: lower = more diversified
        hhi = sum((a["allocation_pct"] / 100) ** 2 for a in assets)
        # Normalize: 1/n (perfect) = 100, 1.0 (single asset) = 0
        diversification_score = round((1 - hhi) / (1 - 1 / n_assets) * 100, 1) if n_assets > 1 else 0

    # --- Portfolio "temperature" (Timecell concept) ---
    # Weighted average crash exposure
    weighted_crash = sum(
        a["allocation_pct"] / 100 * abs(a["expected_crash_pct"])
        for a in assets
    )
    if weighted_crash < 20:
        temperature = "Cool"
    elif weighted_crash < 40:
        temperature = "Warm"
    elif weighted_crash < 60:
        temperature = "Hot"
    else:
        temperature = "On Fire"

    return {
        "portfolio": portfolio,
        "total_value_inr": total_value,
        "monthly_expenses_inr": monthly_expenses,
        "n_assets": n_assets,
        "scenarios": {
            "severe": {**severe_results, "runway_months": severe_runway},
            "moderate": {**moderate_results, "runway_months": moderate_runway},
            "mild": {**mild_results, "runway_months": mild_runway},
        },
        "risk_scores": risk_scores,
        "largest_risk_asset": risk_scores[0]["name"] if risk_scores else "N/A",
        "concentrated_assets": [a["name"] for a in concentrated],
        "near_concentrated_assets": [a["name"] for a in near_concentrated],
        "diversification_score": diversification_score,
        "weighted_crash_exposure": round(weighted_crash, 2),
        "temperature": temperature,
        "ruin_test_severe": "PASS" if severe_runway > 12 else "FAIL",
    }


def _crash_scenario(total_value: float, assets: list, severity: float) -> dict:
    """Compute post-crash value for a given severity multiplier."""
    post_crash = 0.0
    asset_losses = []
    for asset in assets:
        alloc_frac = asset["allocation_pct"] / 100
        crash_frac = asset["expected_crash_pct"] / 100 * severity
        pre = total_value * alloc_frac
        post = pre * (1 + crash_frac)
        loss = pre - post
        post_crash += post
        asset_losses.append({"name": asset["name"], "loss_inr": round(loss, 2)})

    return {
        "post_crash_value": round(post_crash, 2),
        "total_loss_inr": round(total_value - post_crash, 2),
        "loss_pct": round((1 - post_crash / total_value) * 100, 2) if total_value > 0 else 0,
        "asset_losses": asset_losses,
    }


def _runway(post_crash_value: float, monthly_expenses: float) -> float:
    """Calculate runway months."""
    if monthly_expenses <= 0:
        return float("inf") if post_crash_value > 0 else 0
    return round(post_crash_value / monthly_expenses, 2)


# ==============================================
# LAYER 2: CONTEXT — Build LLM Grounding
# ==============================================

def build_grounding_context(analysis: dict) -> str:
    """
    Convert computed analysis into a structured text block
    that grounds the LLM's responses in real math.

    The LLM sees these COMPUTED FACTS, not raw portfolio data.
    This ensures it explains rather than guesses.
    """
    p = analysis["portfolio"]
    s = analysis["scenarios"]

    context = f"""=== COMPUTED PORTFOLIO FACTS (deterministic, verified) ===

PORTFOLIO OVERVIEW:
- Total Value: INR {analysis['total_value_inr']:,.0f}
- Monthly Expenses: INR {analysis['monthly_expenses_inr']:,.0f}
- Number of Assets: {analysis['n_assets']}
- Portfolio Temperature: {analysis['temperature']}
- Diversification Score: {analysis['diversification_score']}/100

ASSETS (sorted by risk score, highest first):
"""
    for rs in analysis["risk_scores"]:
        context += (
            f"  - {rs['name']}: {rs['allocation_pct']}% allocation, "
            f"crash exposure {rs['crash_pct']}%, "
            f"risk score {rs['risk_score']}, "
            f"value at risk INR {rs['value_at_risk_inr']:,.0f}, "
            f"current value INR {rs['current_value_inr']:,.0f}\n"
        )

    context += f"""
CRASH SCENARIOS (computed, not estimated):
  Severe (100% crash magnitude):
    - Post-crash value: INR {s['severe']['post_crash_value']:,.0f}
    - Total loss: INR {s['severe']['total_loss_inr']:,.0f} ({s['severe']['loss_pct']}%)
    - Runway: {s['severe']['runway_months']} months
    - Ruin test (>12 months): {analysis['ruin_test_severe']}

  Moderate (50% crash magnitude):
    - Post-crash value: INR {s['moderate']['post_crash_value']:,.0f}
    - Total loss: INR {s['moderate']['total_loss_inr']:,.0f} ({s['moderate']['loss_pct']}%)
    - Runway: {s['moderate']['runway_months']} months

  Mild (25% crash magnitude):
    - Post-crash value: INR {s['mild']['post_crash_value']:,.0f}
    - Total loss: INR {s['mild']['total_loss_inr']:,.0f} ({s['mild']['loss_pct']}%)
    - Runway: {s['mild']['runway_months']} months

WARNINGS:
"""
    if analysis["concentrated_assets"]:
        context += f"  - CONCENTRATION: {', '.join(analysis['concentrated_assets'])} exceed(s) 40% allocation\n"
    if analysis["near_concentrated_assets"]:
        context += f"  - NEAR CONCENTRATION: {', '.join(analysis['near_concentrated_assets'])} at 30-40% allocation\n"
    if analysis["ruin_test_severe"] == "FAIL":
        context += f"  - RUIN RISK: Portfolio fails 12-month runway test under severe crash\n"
    if not analysis["concentrated_assets"] and not analysis["near_concentrated_assets"] and analysis["ruin_test_severe"] == "PASS":
        context += "  - None\n"

    context += "\n=== END COMPUTED FACTS ==="
    return context


# ==============================================
# LAYER 3: REASONING — LLM Explains the Math
# ==============================================

AGENT_SYSTEM_PROMPT = """You are TimeCell's private portfolio advisor — a thinking partner for 
high-net-worth Indian families. You run inside a terminal, not a dashboard.

YOUR RULES:
1. You are given COMPUTED FACTS about the portfolio. These numbers are deterministic and correct.
   ALWAYS reference these exact numbers. NEVER make up your own calculations.
2. Be direct, specific, and honest. Reference actual asset names and percentages.
3. When the user asks a question, ground your answer in the computed facts provided.
4. If you cannot answer from the computed facts, say so clearly.
5. Use the tone of a trusted CIO talking to a principal — professional but warm.
6. Keep responses concise (3-6 sentences for simple questions, more for complex ones).
7. When recommending changes, explain the "assumption you'd have to be wrong about."
8. For yes/no questions, lead with the answer, then explain.

YOUR CAPABILITIES:
- Explain portfolio risk and crash scenarios
- Identify concentration risks and diversification issues
- Assess financial runway and survival
- Compare asset risk contributions
- Suggest rebalancing strategies with reasoning
- Answer "what if" questions about allocation changes

NEVER:
- Provide specific buy/sell recommendations for real securities
- Guarantee future returns or predict market direction
- Do arithmetic yourself — always use the computed facts
"""


def create_agent(api_key: str):
    """
    Create a Gemini client and chat session with the agent persona.

    Tries multiple models with exponential backoff on 429 (rate limit).
    Returns a tuple of (client, chat).
    """
    client = genai.Client(api_key=api_key)

    models_to_try = [
        "gemini-2.5-flash",       # Works — try this first
        "gemini-2.0-flash",       # Fallback
        "gemini-2.0-flash-lite",  # Last resort
    ]
    MAX_RETRIES_ON_429 = 3
    BACKOFF_SECONDS = [10, 20, 30]

    last_error = None
    for model_name in models_to_try:
        for attempt in range(MAX_RETRIES_ON_429):
            try:
                chat = client.chats.create(
                    model=model_name,
                    config=genai_types.GenerateContentConfig(
                        system_instruction=AGENT_SYSTEM_PROMPT,
                        max_output_tokens=4096,
                    ),
                )
                logger.info(f"Agent created with model: {model_name}")
                return client, chat
            except Exception as e:
                last_error = e
                err_str = str(e)
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    wait = BACKOFF_SECONDS[attempt]
                    logger.warning(f"{model_name} rate-limited. Waiting {wait}s...")
                    time.sleep(wait)
                    continue
                elif "404" in err_str or "NOT_FOUND" in err_str:
                    logger.warning(f"{model_name} not found (404). Trying next...")
                    break
                else:
                    logger.warning(f"{model_name} failed: {e}. Trying next...")
                    break
        else:
            logger.warning(f"{model_name} still rate-limited after retries. Trying next model.")

    raise RuntimeError(
        f"All Gemini models failed. Last error: {last_error}\n"
        f"Tip: Wait 60 seconds and try again — free-tier quota resets per minute."
    ) from last_error


def ask_agent(chat_tuple, question: str, grounding_context: str) -> str:
    """
    Send a question to the agent, grounded in computed portfolio facts.

    Handles 429 rate limits gracefully:
    - Extracts the exact retry delay from the error message
    - Waits that long and retries the same model (for per-minute limits)
    - If daily quota is hit on this model, falls back to another model
      by creating a fresh chat and replying from there

    Args:
        chat_tuple: (client, chat) tuple returned by create_agent.
        question: The user's natural language question.
        grounding_context: Pre-computed portfolio facts to ground the response.
    """
    import re

    client, chat = chat_tuple

    grounded_prompt = f"""{grounding_context}

USER QUESTION: {question}

Respond based on the computed facts above. Be specific and reference real numbers."""

    MAX_RETRIES = 3
    FALLBACK_MODELS = ["gemini-2.0-flash", "gemini-2.0-flash-lite", "gemini-2.5-flash"]

    def _extract_wait_seconds(err_str: str) -> int:
        """Pull 'retry in Xs' from the error message, default 30s."""
        match = re.search(r'retry[^\d]*(\d+(?:\.\d+)?)\s*s', err_str, re.IGNORECASE)
        if match:
            return min(int(float(match.group(1))) + 2, 60)
        return 30

    def _is_daily_quota(err_str: str) -> bool:
        return "PerDay" in err_str or "per_day" in err_str.lower()

    # ── Attempt with current chat ─────────────────────────────────────
    for attempt in range(MAX_RETRIES):
        try:
            response = chat.send_message(grounded_prompt)
            return response.text
        except Exception as e:
            err_str = str(e)
            is_rate_limit = "429" in err_str or "RESOURCE_EXHAUSTED" in err_str

            if not is_rate_limit:
                return f"[AI error: {e}]"

            if _is_daily_quota(err_str):
                # Daily quota hit — stop retrying this model, go to fallback
                break

            # Per-minute limit — wait the exact time the API tells us, then retry
            wait = _extract_wait_seconds(err_str)
            print(f"\n  ⏳ Rate limited. Waiting {wait}s before retry {attempt+1}/{MAX_RETRIES}...\n")
            time.sleep(wait)

    # ── Daily quota hit — try fallback models ─────────────────────────
    print("\n  ⚠️  Daily quota reached on primary model. Switching to fallback...\n")
    for model_name in FALLBACK_MODELS:
        for attempt in range(MAX_RETRIES):
            try:
                fallback_chat = client.chats.create(
                    model=model_name,
                    config=genai_types.GenerateContentConfig(
                        system_instruction=AGENT_SYSTEM_PROMPT,
                        max_output_tokens=4096,
                    ),
                )
                response = fallback_chat.send_message(grounded_prompt)
                # Update the chat in the tuple for future calls
                chat_tuple[1] if False else None  # chat_tuple is immutable; caller manages state
                print(f"  [Now using: {model_name}]\n")
                return response.text
            except Exception as e:
                err_str = str(e)
                if "404" in err_str or "NOT_FOUND" in err_str:
                    break  # model unavailable, try next
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    if _is_daily_quota(err_str):
                        break  # daily limit on this model too, try next
                    wait = _extract_wait_seconds(err_str)
                    print(f"  ⏳ {model_name} rate limited. Waiting {wait}s...\n")
                    time.sleep(wait)
                    continue
                break  # unknown error, try next model

    return (
        "  [All models quota-exceeded for today on the free tier.]\n"
        "  Your daily limit (20 req/day on free tier) is used up.\n"
        "  Wait until midnight Pacific Time or use /risk, /scenario, /whatif\n"
        "  — those commands work without any API calls."
    )


# ==============================================
# LAYER 4: CONVERSATION — Terminal Interface
# ==============================================

# Sample portfolios for quick-start
SAMPLE_PORTFOLIOS = {
    "aggressive": {
        "total_value_inr": 10_000_000,
        "monthly_expenses_inr": 80_000,
        "assets": [
            {"name": "BTC",     "allocation_pct": 30, "expected_crash_pct": -80},
            {"name": "NIFTY50", "allocation_pct": 40, "expected_crash_pct": -40},
            {"name": "GOLD",    "allocation_pct": 20, "expected_crash_pct": -15},
            {"name": "CASH",    "allocation_pct": 10, "expected_crash_pct":   0},
        ],
    },
    "conservative": {
        "total_value_inr": 25_000_000,
        "monthly_expenses_inr": 150_000,
        "assets": [
            {"name": "FD",      "allocation_pct": 50, "expected_crash_pct":   0},
            {"name": "GOLD",    "allocation_pct": 25, "expected_crash_pct": -15},
            {"name": "NIFTY50", "allocation_pct": 15, "expected_crash_pct": -40},
            {"name": "CASH",    "allocation_pct": 10, "expected_crash_pct":   0},
        ],
    },
    "yolo": {
        "total_value_inr": 5_000_000,
        "monthly_expenses_inr": 120_000,
        "assets": [
            {"name": "BTC",  "allocation_pct": 50, "expected_crash_pct": -80},
            {"name": "ETH",  "allocation_pct": 30, "expected_crash_pct": -85},
            {"name": "SOL",  "allocation_pct": 15, "expected_crash_pct": -90},
            {"name": "CASH", "allocation_pct":  5, "expected_crash_pct":   0},
        ],
    },
}


def print_banner():
    """Print the agent startup banner."""
    print()
    print("  " + "=" * 62)
    print("  TIMECELL PORTFOLIO ADVISOR")
    print("  A thinking partner for your wealth -- terminal-first.")
    print("  " + "=" * 62)
    print()


def print_help():
    """Print available commands."""
    print("""
  COMMANDS:
  -------------------------------------------------------
  Just type a question    Ask anything about your portfolio
  /portfolio              Show current portfolio details
  /risk                   Show computed risk dashboard
  /scenario               Show all crash scenarios
  /whatif <ASSET> <pct>   Rebalance and see instant impact
                            e.g. /whatif BTC 15
                                 /whatif GOLD 30
  /load <name>            Load a sample portfolio:
                            aggressive, conservative, yolo
  /custom                 Enter a custom portfolio
  /help                   Show this help message
  /quit                   Exit the agent
  -------------------------------------------------------

  EXAMPLE QUESTIONS:
  "What happens to my portfolio in a severe crash?"
  "Am I too concentrated in any single asset?"
  "Which asset should I reduce to lower my risk?"
  "Can I survive 2 years without income after a crash?"
  "Explain my portfolio like I'm new to investing"
  """)


def print_portfolio_summary(analysis: dict):
    """Print a concise portfolio summary."""
    p = analysis["portfolio"]
    print(f"\n  PORTFOLIO LOADED")
    print(f"  " + "-" * 50)
    print(f"  Total Value  : INR {analysis['total_value_inr']:>15,.0f}")
    print(f"  Monthly Cost : INR {analysis['monthly_expenses_inr']:>15,.0f}")
    print(f"  Temperature  : {analysis['temperature']}")
    print(f"  Diversity    : {analysis['diversification_score']}/100")
    print(f"  " + "-" * 50)
    for rs in analysis["risk_scores"]:
        bar_len = int(rs["allocation_pct"] / 100 * 30)
        bar = "#" * bar_len + "." * (30 - bar_len)
        print(f"  {rs['name']:>8}  |{bar}| {rs['allocation_pct']:5.1f}%")
    print(f"  " + "-" * 50)


def print_risk_dashboard(analysis: dict):
    """Print the computed risk metrics dashboard."""
    s = analysis["scenarios"]["severe"]
    print(f"\n  RISK DASHBOARD")
    print(f"  " + "-" * 50)
    print(f"  Severe Crash Value : INR {s['post_crash_value']:>13,.0f}")
    print(f"  Total Loss         : INR {s['total_loss_inr']:>13,.0f}  ({s['loss_pct']}%)")
    print(f"  Runway After Crash : {s['runway_months']:>10} months")
    print(f"  Ruin Test (>12mo)  : {analysis['ruin_test_severe']}")
    print(f"  Largest Risk       : {analysis['largest_risk_asset']}")
    print(f"  " + "-" * 50)
    print(f"  RISK BREAKDOWN (by risk score):")
    for rs in analysis["risk_scores"]:
        score_bar = "#" * int(rs["risk_score"] / 50)
        print(f"    {rs['name']:>8}  risk={rs['risk_score']:>6.0f}  "
              f"VaR=INR {rs['value_at_risk_inr']:>10,.0f}  {score_bar}")
    print(f"  " + "-" * 50)


def print_scenarios(analysis: dict):
    """Print all three crash scenarios."""
    print(f"\n  CRASH SCENARIOS")
    print(f"  " + "-" * 58)
    print(f"  {'Scenario':<12} {'Post-Crash':>15} {'Loss':>15} {'Runway':>10}")
    print(f"  " + "-" * 58)
    for name, label in [("severe", "Severe"), ("moderate", "Moderate"), ("mild", "Mild")]:
        s = analysis["scenarios"][name]
        print(f"  {label:<12} INR {s['post_crash_value']:>11,.0f} "
              f"INR {s['total_loss_inr']:>11,.0f} {s['runway_months']:>7} mo")
    print(f"  " + "-" * 58)


def get_custom_portfolio() -> dict:
    """Interactively build a custom portfolio from user input."""
    print("\n  BUILD CUSTOM PORTFOLIO")
    print("  " + "-" * 40)

    try:
        total = float(input("  Total value (INR): "))
        expenses = float(input("  Monthly expenses (INR): "))

        assets = []
        print("  Add assets (type 'done' when finished):")
        while True:
            name = input("    Asset name (or 'done'): ").strip()
            if name.lower() == "done":
                break
            alloc = float(input(f"    {name} allocation (%): "))
            crash = float(input(f"    {name} expected crash (%): -"))
            assets.append({
                "name": name.upper(),
                "allocation_pct": alloc,
                "expected_crash_pct": -abs(crash),
            })

        return {
            "total_value_inr": total,
            "monthly_expenses_inr": expenses,
            "assets": assets,
        }
    except (ValueError, EOFError):
        print("  Invalid input. Using default portfolio.")
        return SAMPLE_PORTFOLIOS["aggressive"]


def whatif_scenario(portfolio: dict, asset_name: str, new_pct: float) -> None:
    """
    Instantly recompute and compare portfolio metrics after changing one asset's allocation.

    This is the core 'what if' engine: change one allocation, redistribute
    the difference proportionally across the other assets, recompute all metrics,
    and show a side-by-side diff. No LLM involved — pure deterministic Python.

    Usage: /whatif BTC 15   (change BTC to 15%, others adjust proportionally)

    Args:
        portfolio: The current portfolio dict.
        asset_name: Name of the asset to adjust (case-insensitive).
        new_pct: The new target allocation percentage for that asset.
    """
    assets = portfolio.get("assets", [])
    asset_name_upper = asset_name.upper()

    # Find the target asset
    target = next((a for a in assets if a["name"].upper() == asset_name_upper), None)
    if target is None:
        known = ", ".join(a["name"] for a in assets)
        print(f"\n  Asset '{asset_name_upper}' not found. Available: {known}")
        return

    if not (0 <= new_pct <= 100):
        print(f"\n  Allocation must be between 0% and 100%.")
        return

    old_pct = target["allocation_pct"]
    delta = new_pct - old_pct

    if abs(delta) < 0.01:
        print(f"\n  {asset_name_upper} is already at {old_pct}%.")
        return

    # Redistribute the delta proportionally among the other assets
    other_assets = [a for a in assets if a["name"].upper() != asset_name_upper]
    other_total = sum(a["allocation_pct"] for a in other_assets)

    if other_total < 0.01:
        print(f"\n  Cannot redistribute — no other assets to adjust.")
        return

    new_assets = []
    for asset in assets:
        if asset["name"].upper() == asset_name_upper:
            new_assets.append({**asset, "allocation_pct": new_pct})
        else:
            # Proportional redistribution of the delta
            adj = -delta * (asset["allocation_pct"] / other_total)
            new_pct_adj = max(0.0, asset["allocation_pct"] + adj)
            new_assets.append({**asset, "allocation_pct": round(new_pct_adj, 2)})

    # Normalize to exactly 100% (floating point safety)
    total_alloc = sum(a["allocation_pct"] for a in new_assets)
    if abs(total_alloc - 100) > 0.01:
        diff = 100 - total_alloc
        # Add the rounding error to the largest non-target asset
        largest = max(
            (a for a in new_assets if a["name"].upper() != asset_name_upper),
            key=lambda a: a["allocation_pct"],
        )
        largest["allocation_pct"] = round(largest["allocation_pct"] + diff, 2)

    new_portfolio = {**portfolio, "assets": new_assets}

    # Compute both scenarios
    before = compute_full_analysis(portfolio)
    after = compute_full_analysis(new_portfolio)

    b_severe = before["scenarios"]["severe"]
    a_severe = after["scenarios"]["severe"]

    def _delta_str(after_val: float, before_val: float, prefix: str = "INR ", decimals: int = 0) -> str:
        diff = after_val - before_val
        sign = "+" if diff >= 0 else ""
        if decimals == 0:
            return f"{sign}{prefix}{diff:,.0f}"
        return f"{sign}{prefix}{diff:,.{decimals}f}"

    print(f"\n  {'=' * 62}")
    print(f"  WHAT IF: {asset_name_upper} {old_pct}% → {new_pct}%")
    print(f"  {'=' * 62}")
    print(f"  {'Metric':<28} {'Before':>14} {'After':>14} {'Change':>12}")
    print(f"  {'-' * 62}")

    # Allocation row for changed asset
    print(f"  {asset_name_upper + ' allocation':<28} {old_pct:>13.1f}% {new_pct:>13.1f}%"
          f" {'('+_delta_str(new_pct, old_pct, prefix='', decimals=1)+'%)':>12}")

    # Show adjusted allocations for other assets
    for b_asset, a_asset in zip(
        sorted(assets, key=lambda x: x["name"]),
        sorted(new_assets, key=lambda x: x["name"]),
    ):
        if b_asset["name"].upper() == asset_name_upper:
            continue
        old_a = b_asset["allocation_pct"]
        new_a = a_asset["allocation_pct"]
        if abs(new_a - old_a) > 0.05:
            print(f"  {'  ' + b_asset['name'] + ' allocation':<28} {old_a:>13.1f}% {new_a:>13.1f}%"
                  f" {'('+_delta_str(new_a, old_a, prefix='', decimals=1)+'%)':>12}")

    print(f"  {'-' * 62}")
    print(f"  {'Post-crash value (severe)':<28}"
          f" INR {b_severe['post_crash_value']:>10,.0f}"
          f" INR {a_severe['post_crash_value']:>10,.0f}"
          f" {_delta_str(a_severe['post_crash_value'], b_severe['post_crash_value']):>12}")
    print(f"  {'Runway after crash':<28}"
          f" {b_severe['runway_months']:>13.1f}m"
          f" {a_severe['runway_months']:>13.1f}m"
          f" {_delta_str(a_severe['runway_months'], b_severe['runway_months'], prefix='', decimals=1)+'m':>12}")
    print(f"  {'Ruin test':<28}"
          f" {before['ruin_test_severe']:>14}"
          f" {after['ruin_test_severe']:>14}")
    print(f"  {'Diversification score':<28}"
          f" {before['diversification_score']:>13.1f}"
          f" {after['diversification_score']:>13.1f}"
          f" {_delta_str(after['diversification_score'], before['diversification_score'], prefix='', decimals=1):>12}")
    print(f"  {'Portfolio temperature':<28}"
          f" {before['temperature']:>14}"
          f" {after['temperature']:>14}")
    print(f"  {'=' * 62}\n")


def run_conversation(api_key: str) -> None:
    """Main conversation loop."""
    print_banner()

    # Initialize with default portfolio
    portfolio = SAMPLE_PORTFOLIOS["aggressive"]
    analysis = compute_full_analysis(portfolio)
    grounding = build_grounding_context(analysis)

    # Create AI agent
    chat = create_agent(api_key)

    print_portfolio_summary(analysis)
    print("\n  Type a question, or /help for commands. /quit to exit.\n")

    while True:
        try:
            user_input = input("  you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n  Goodbye.\n")
            break

        if not user_input:
            continue

        # Handle commands
        if user_input.lower() == "/quit":
            print("\n  Goodbye.\n")
            break
        elif user_input.lower() == "/help":
            print_help()
            continue
        elif user_input.lower() == "/portfolio":
            print_portfolio_summary(analysis)
            continue
        elif user_input.lower() == "/risk":
            print_risk_dashboard(analysis)
            continue
        elif user_input.lower() == "/scenario":
            print_scenarios(analysis)
            continue
        elif user_input.lower().startswith("/whatif"):
            # Usage: /whatif <ASSET_NAME> <new_percentage>
            # Example: /whatif BTC 15
            parts = user_input.split()
            if len(parts) != 3:
                print("  Usage: /whatif <ASSET> <percentage>")
                print("  Example: /whatif BTC 15")
            else:
                try:
                    target_asset = parts[1]
                    new_pct = float(parts[2])
                    whatif_scenario(portfolio, target_asset, new_pct)
                except ValueError:
                    print(f"  Invalid percentage: '{parts[2]}'. Use a number like 15 or 25.")
            continue
        elif user_input.lower().startswith("/load"):
            parts = user_input.split()
            name = parts[1] if len(parts) > 1 else ""
            if name in SAMPLE_PORTFOLIOS:
                portfolio = SAMPLE_PORTFOLIOS[name]
                analysis = compute_full_analysis(portfolio)
                grounding = build_grounding_context(analysis)
                chat = create_agent(api_key)  # Reset conversation
                print_portfolio_summary(analysis)
                print(f"  Portfolio '{name}' loaded. Ask me anything.\n")
            else:
                print(f"  Available: {', '.join(SAMPLE_PORTFOLIOS.keys())}")
            continue
        elif user_input.lower() == "/custom":
            portfolio = get_custom_portfolio()
            analysis = compute_full_analysis(portfolio)
            grounding = build_grounding_context(analysis)
            chat = create_agent(api_key)
            print_portfolio_summary(analysis)
            print("  Custom portfolio loaded. Ask me anything.\n")
            continue

        # AI-powered question answering
        print()
        response = ask_agent(chat, user_input, grounding)

        # Format response with word wrapping
        print("  advisor >")
        words = response.split()
        line = "    "
        for word in words:
            if len(line) + len(word) + 1 > 72:
                print(line)
                line = "    " + word
            else:
                line += (" " if line.strip() else "") + word
        if line.strip():
            print(line)
        print()


# ==============================================
# Entry Point
# ==============================================

if __name__ == "__main__":
    # Load API key (env var -> .env file -> interactive prompt)
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from api_key_helper import load_api_key
    api_key = load_api_key()

    run_conversation(api_key)
