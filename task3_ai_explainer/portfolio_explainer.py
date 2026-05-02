"""
Task 03 - AI-Powered Portfolio Explainer
Timecell.ai Summer Internship 2025 Technical Assessment

Uses Google Gemini to generate a plain-English explanation of a portfolio's
risk profile, written as a friendly but honest financial advisor.

API: Google Gemini (gemini-2.0-flash)
Setup: Get a free API key at https://aistudio.google.com

Usage:
    export GEMINI_API_KEY="your-key-here"    (Linux/Mac)
    set GEMINI_API_KEY=your-key-here         (Windows)
    python portfolio_explainer.py
"""

import sys
import io
import os
import json
import time
import logging
from typing import Any

import google.genai as genai
from google.genai import types as genai_types

# Ensure UTF-8 output on Windows terminals
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')


# ---------------------------------------------
# Logging
# ---------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------
# Prompt Engineering
# ---------------------------------------------

# APPROACH:
# We use a two-part prompt strategy:
#   1. SYSTEM PROMPT - Sets the persona (financial advisor) and output format.
#      This stays constant across all calls.
#   2. USER PROMPT  - Injects the portfolio data and any tone configuration.
#      This is dynamically generated per portfolio.
#
# KEY DESIGN DECISIONS:
#   - We provide the EXACT output format as a JSON schema so the LLM returns
#     structured, parseable data (not free-form text we'd have to regex).
#   - The tone parameter adjusts vocabulary complexity and explanation depth.
#   - We include the raw portfolio numbers in the prompt so the LLM can
#     reference specific allocations and crash percentages.
#
# ITERATIONS:
#   v1: Free-form text prompt -> inconsistent output structure
#   v2: Added JSON schema -> consistent but sometimes included markdown fences
#   v3: Added "Do NOT wrap in markdown" instruction -> clean JSON every time
#   v4: Added tone parameter for bonus feature
#   v5: Pre-compute all arithmetic in Python, inject verified numbers into prompt
#       (LLMs hallucinate numbers; they should explain, not calculate)
#       This mirrors the Task 4 architecture: compute first, then explain.

SYSTEM_PROMPT = """You are a friendly but honest financial advisor at a premium Indian wealth 
management firm. You explain portfolio risk to clients clearly and accurately.

You MUST respond ONLY with a valid JSON object (no markdown fences, no extra text).
The JSON must have exactly these keys:

{
    "risk_summary": "A 3-4 sentence plain-English summary of the portfolio's risk level. 
                      Reference specific assets and percentages.",
    "doing_well": "One specific thing the investor is doing well. Be concrete, not generic.",
    "should_change": "One specific thing the investor should consider changing, and WHY. 
                      Give a clear reason tied to their actual allocation.",
    "verdict": "Exactly one of: 'Aggressive', 'Balanced', or 'Conservative'"
}

Rules:
- Be specific. Reference the actual asset names and percentages from the portfolio.
- Be honest. If the portfolio is risky, say so — but kindly.
- The verdict must be EXACTLY one of the three options, nothing else.
- Do NOT wrap the JSON in markdown code fences or backticks.
- Do NOT include any text before or after the JSON object.
"""


def build_tone_instruction(tone: str) -> str:
    """
    Return a tone-specific instruction to prepend to the user prompt.

    Args:
        tone: One of 'beginner', 'experienced', or 'expert'.

    Returns:
        A string with tone-appropriate instructions for the LLM.
    """
    tone_map = {
        "beginner": (
            "The client is a complete beginner with zero financial knowledge. "
            "Use simple everyday language. Avoid all jargon. Use analogies "
            "(e.g., 'think of it like putting all your eggs in one basket'). "
            "Explain what a crash means. Keep sentences short."
        ),
        "experienced": (
            "The client has moderate financial knowledge. They understand terms "
            "like 'allocation', 'diversification', and 'volatility'. Be direct "
            "and concise. You can reference market concepts without explaining them."
        ),
        "expert": (
            "The client is a sophisticated investor. Use precise financial terminology "
            "freely — Sharpe ratio, drawdown, correlation, tail risk, etc. Be analytical "
            "and data-driven. Skip basic explanations and focus on nuanced insights."
        ),
    }
    return tone_map.get(tone, tone_map["experienced"])


def _compute_metrics_for_prompt(portfolio: dict) -> dict:
    """
    Pre-compute all key risk metrics deterministically before sending to the LLM.

    WHY THIS MATTERS:
    LLMs are bad at arithmetic. If we only give the LLM raw allocation percentages
    and ask it to compute crash values, it will hallucinate numbers. Instead, we
    run the deterministic Python math here and feed the LLM verified facts to
    explain — not calculate. This mirrors the architecture used in Task 4.

    Returns a dict of computed metrics to inject into the prompt.
    """
    total = portfolio.get("total_value_inr", 0)
    expenses = portfolio.get("monthly_expenses_inr", 0)
    assets = portfolio.get("assets", [])

    # Severe crash (100% magnitude)
    severe_post = sum(
        total * (a["allocation_pct"] / 100) * (1 + a["expected_crash_pct"] / 100)
        for a in assets
    )
    severe_loss_pct = round((1 - severe_post / total) * 100, 1) if total > 0 else 0
    severe_runway = (severe_post / expenses) if expenses > 0 else float("inf")
    ruin_test = "PASS" if severe_runway > 12 else "FAIL"

    # Moderate crash (50% magnitude)
    moderate_post = sum(
        total * (a["allocation_pct"] / 100) * (1 + a["expected_crash_pct"] / 100 * 0.5)
        for a in assets
    )

    # Risk score per asset
    risk_scores = sorted(
        [(a["name"], a["allocation_pct"] * abs(a["expected_crash_pct"])) for a in assets],
        key=lambda x: x[1], reverse=True,
    )

    # Weighted crash exposure
    weighted_crash = sum(a["allocation_pct"] / 100 * abs(a["expected_crash_pct"]) for a in assets)

    return {
        "severe_post_crash": round(severe_post, 0),
        "severe_loss_pct": severe_loss_pct,
        "severe_runway": round(severe_runway, 2) if severe_runway != float("inf") else "∞",
        "ruin_test": ruin_test,
        "moderate_post_crash": round(moderate_post, 0),
        "largest_risk_asset": risk_scores[0][0] if risk_scores else "N/A",
        "largest_risk_score": risk_scores[0][1] if risk_scores else 0,
        "weighted_crash_exposure": round(weighted_crash, 1),
        "concentration_warning": any(a["allocation_pct"] > 40 for a in assets),
    }


def build_user_prompt(portfolio: dict, tone: str = "experienced") -> str:
    """
    Build the user-facing prompt with portfolio data, tone instructions,
    AND pre-computed risk metrics so the LLM explains — never calculates.

    DESIGN: We pre-compute all arithmetic in Python (deterministic, correct)
    and inject the verified numbers into the prompt. The LLM's only job is
    to translate these facts into clear, accurate natural language.

    Args:
        portfolio: The portfolio dictionary (same structure as Task 1).
        tone: One of 'beginner', 'experienced', or 'expert'.

    Returns:
        The complete user prompt string.
    """
    tone_instruction = build_tone_instruction(tone)

    # Pre-compute metrics — LLM explains these, does not recalculate them
    metrics = _compute_metrics_for_prompt(portfolio)

    # Format assets into a readable table for the LLM
    assets_text = ""
    for asset in portfolio.get("assets", []):
        risk_score = asset["allocation_pct"] * abs(asset["expected_crash_pct"])
        assets_text += (
            f"  - {asset['name']}: {asset['allocation_pct']}% allocation, "
            f"crash exposure {asset['expected_crash_pct']}%, "
            f"risk score {risk_score:.0f}\n"
        )

    prompt = f"""TONE: {tone_instruction}

PORTFOLIO DATA:
- Total value: INR {portfolio.get('total_value_inr', 0):,}
- Monthly expenses: INR {portfolio.get('monthly_expenses_inr', 0):,}
- Assets (by risk score):
{assets_text}
PRE-COMPUTED RISK METRICS (these numbers are mathematically verified — reference them directly):
- Post-crash value (severe):   INR {metrics['severe_post_crash']:,.0f}  ({metrics['severe_loss_pct']}% loss)
- Post-crash value (moderate): INR {metrics['moderate_post_crash']:,.0f}
- Runway after severe crash:   {metrics['severe_runway']} months
- Ruin test (>12 months):      {metrics['ruin_test']}
- Highest-risk asset:          {metrics['largest_risk_asset']} (risk score: {metrics['largest_risk_score']:.0f})
- Weighted crash exposure:     {metrics['weighted_crash_exposure']}% of portfolio
- Concentration warning:       {'YES — one asset exceeds 40%' if metrics['concentration_warning'] else 'No'}

Use the pre-computed numbers above in your explanation. Do not recalculate.
Analyse this portfolio's risk and respond with the JSON object as instructed."""

    return prompt


# ---------------------------------------------
# API Call
# ---------------------------------------------

def call_gemini(system_prompt: str, user_prompt: str, api_key: str,
                max_tokens: int = 4096) -> str:
    """
    Make a single call to the Gemini API and return the raw text response.

    Uses the new google.genai SDK (v1.x) — the older google.generativeai
    package is deprecated as of 2025.

    Args:
        system_prompt: The system-level instruction.
        user_prompt: The user-level prompt with portfolio data.
        api_key: Google Gemini API key.

    Returns:
        Raw response text from the LLM.

    Raises:
        RuntimeError: If all model attempts fail.
    """
    client = genai.Client(api_key=api_key)

    # Models in order of preference — all confirmed available on free-tier v1beta.
    # gemini-1.5-flash is excluded (deprecated on v1beta → 404).
    models_to_try = [
        "gemini-2.5-flash",       # Works — try this first
        "gemini-2.0-flash",       # Fallback
        "gemini-2.0-flash-lite",  # Last resort
    ]

    # On 429 (rate limit) we wait and retry the SAME model — the model is fine,
    # just the free-tier RPM is hit. Giving up and switching models doesn't help.
    MAX_RETRIES_ON_429 = 3
    BACKOFF_SECONDS = [10, 20, 30]  # wait 10s, then 20s, then 30s

    last_error = None
    for model_name in models_to_try:
        for attempt in range(MAX_RETRIES_ON_429):
            logger.info(f"Calling Gemini API ({model_name}, attempt {attempt + 1})...")
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=user_prompt,
                    config=genai_types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        max_output_tokens=max_tokens,
                    ),
                )
                raw_text = response.text
                logger.info(f"API response received from {model_name}.")
                return raw_text

            except Exception as e:
                last_error = e
                err_str = str(e)

                # 429 = rate limit hit. Wait and retry the same model.
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    wait = BACKOFF_SECONDS[attempt]
                    logger.warning(
                        f"{model_name} rate-limited (429). "
                        f"Waiting {wait}s before retry {attempt + 1}/{MAX_RETRIES_ON_429}..."
                    )
                    time.sleep(wait)
                    continue  # retry same model

                # 404 = model doesn't exist on this account. Skip immediately.
                elif "404" in err_str or "NOT_FOUND" in err_str:
                    logger.warning(f"{model_name} not found (404). Skipping to next model.")
                    break  # exit retry loop, try next model

                # Any other error — skip model
                else:
                    logger.warning(f"{model_name} failed: {type(e).__name__}. Trying next model.")
                    break
        else:
            # Exhausted all retries for this model on 429
            logger.warning(f"{model_name} still rate-limited after {MAX_RETRIES_ON_429} retries. Trying next model.")

    raise RuntimeError(
        f"All Gemini models failed after retries. Last error: {last_error}\n"
        f"Tip: Wait 60 seconds and try again — free-tier RPM quota resets per minute."
    ) from last_error


# ---------------------------------------------
# Output Parsing
# ---------------------------------------------

def parse_json_response(raw_text: str) -> dict:
    """
    Parse raw LLM text into a Python dictionary.

    Handles common LLM quirks:
    - Markdown code fences wrapping the JSON (```json ... ```)
    - Extra whitespace or newlines

    Args:
        raw_text: The raw text response from the LLM.

    Returns:
        Parsed dictionary.

    Raises:
        ValueError: If the response cannot be parsed as valid JSON.
    """
    cleaned = raw_text.strip()

    # Strip markdown fences if present (```json ... ``` or ``` ... ```)
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        # Remove first line (```json) and last line (```)
        lines = [l for l in lines if not l.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Failed to parse LLM response as JSON.\n"
            f"Raw response:\n{raw_text}\n"
            f"JSON error: {e}"
        ) from e

    return parsed


def parse_llm_response(raw_text: str) -> dict[str, str]:
    """
    Parse and validate an explanation response from the LLM.

    Wraps parse_json_response with explanation-specific key validation.

    Args:
        raw_text: The raw text response from the LLM.

    Returns:
        Parsed dictionary with keys: risk_summary, doing_well,
        should_change, verdict.

    Raises:
        ValueError: If JSON is invalid or required keys are missing.
    """
    parsed = parse_json_response(raw_text)

    # Validate required keys
    required_keys = ["risk_summary", "doing_well", "should_change", "verdict"]
    missing = [k for k in required_keys if k not in parsed]
    if missing:
        raise ValueError(f"LLM response missing required keys: {missing}")

    # Validate verdict
    valid_verdicts = {"Aggressive", "Balanced", "Conservative"}
    if parsed["verdict"] not in valid_verdicts:
        logger.warning(
            f"Verdict '{parsed['verdict']}' is not standard. "
            f"Expected one of: {valid_verdicts}"
        )

    return parsed


# ---------------------------------------------
# Bonus: Critique Function
# ---------------------------------------------

CRITIQUE_PROMPT = """You are a senior risk analyst reviewing a junior advisor's portfolio 
explanation for accuracy and completeness. 

IMPORTANT DEFINITIONS — use these exact formulas when checking maths:
- post_crash_value = sum of (allocation% × total_value × (1 + crash%)) for each asset
- runway_months = TOTAL post_crash_value ÷ monthly_expenses
  (runway uses the ENTIRE post-crash portfolio value, NOT just liquid assets)
- ruin_test = PASS if runway_months > 12, else FAIL
- risk_score per asset = allocation_pct × abs(crash_pct)

You MUST respond ONLY with a valid JSON object (no markdown fences, no extra text):

{
    "accuracy_score": <integer 1-10>,
    "is_accurate": <true/false>,
    "issues": "Any factual errors or misleading statements (or 'None found' if clean)",
    "suggestion": "One specific way the explanation could be improved"
}

Do NOT wrap in markdown code fences. Respond with raw JSON only."""


def critique_explanation(
    portfolio: dict,
    explanation: dict[str, str],
    api_key: str,
) -> dict[str, Any]:
    """
    Use a second LLM call to critique the first explanation for accuracy.

    This is the bonus feature: an AI reviewing another AI's output.

    Args:
        portfolio: Original portfolio dictionary.
        explanation: The parsed explanation from the first LLM call.
        api_key: Gemini API key.

    Returns:
        Parsed critique dictionary.
    """
    assets_text = ""
    for asset in portfolio.get("assets", []):
        assets_text += (
            f"  - {asset['name']}: {asset['allocation_pct']}% allocation, "
            f"expected crash: {asset['expected_crash_pct']}%\n"
        )

    # Inject pre-computed verified numbers so the critique checks against
    # the correct values, not its own potentially-wrong arithmetic.
    metrics = _compute_metrics_for_prompt(portfolio)

    user_prompt = f"""ORIGINAL PORTFOLIO:
- Total value: INR {portfolio.get('total_value_inr', 0):,}
- Monthly expenses: INR {portfolio.get('monthly_expenses_inr', 0):,}
- Assets:
{assets_text}
VERIFIED PRE-COMPUTED METRICS (these are mathematically correct — use them as ground truth):
- Post-crash value (severe): INR {metrics['severe_post_crash']:,.0f}
- Loss percentage:           {metrics['severe_loss_pct']}%
- Runway after crash:        {metrics['severe_runway']} months  (= total post-crash ÷ monthly expenses)
- Ruin test result:          {metrics['ruin_test']}
- Highest-risk asset:        {metrics['largest_risk_asset']} (risk score {metrics['largest_risk_score']:.0f})
- Concentration warning:     {'YES' if metrics['concentration_warning'] else 'No'}

ADVISOR'S EXPLANATION:
- Risk Summary: {explanation['risk_summary']}
- Doing Well: {explanation['doing_well']}
- Should Change: {explanation['should_change']}
- Verdict: {explanation['verdict']}

Review this explanation for accuracy using the verified metrics above as ground truth.
Respond with the JSON as instructed."""

    logger.info("Calling Gemini API for critique (bonus)...")
    raw_critique = call_gemini(CRITIQUE_PROMPT, user_prompt, api_key, max_tokens=4096)

    return parse_json_response(raw_critique)


# ---------------------------------------------
# Display
# ---------------------------------------------

def print_section(title: str, content: str, width: int = 70) -> None:
    """Print a formatted section with a title bar."""
    print(f"\n  {'=' * width}")
    print(f"  {title}")
    print(f"  {'=' * width}")
    # Word-wrap content to fit within the width
    words = content.split()
    line = "  "
    for word in words:
        if len(line) + len(word) + 1 > width + 2:
            print(line)
            line = "  " + word
        else:
            line += (" " if line.strip() else "") + word
    if line.strip():
        print(line)


def print_explanation(explanation: dict[str, str]) -> None:
    """Print the structured explanation in a clean format."""
    print_section("RISK SUMMARY", explanation["risk_summary"])
    print_section("DOING WELL", explanation["doing_well"])
    print_section("SHOULD CHANGE", explanation["should_change"])

    verdict = explanation["verdict"]
    print(f"\n  {'=' * 70}")
    print(f"  VERDICT:  [ {verdict.upper()} ]")
    print(f"  {'=' * 70}")


def print_critique(critique: dict) -> None:
    """Print the critique results from the second LLM call."""
    print(f"\n  {'~' * 70}")
    print(f"  AI CRITIQUE (Bonus - Second LLM Call)")
    print(f"  {'~' * 70}")
    score = critique.get("accuracy_score", "?")
    accurate = critique.get("is_accurate", "?")
    print(f"  Accuracy Score : {score}/10")
    print(f"  Is Accurate    : {accurate}")
    print_section("Issues Found", critique.get("issues", "N/A"))
    print_section("Suggestion", critique.get("suggestion", "N/A"))


# ---------------------------------------------
# Main Orchestrator
# ---------------------------------------------

def explain_portfolio(
    portfolio: dict,
    api_key: str,
    tone: str = "experienced",
    run_critique: bool = True,
) -> dict[str, Any]:
    """
    Full pipeline: build prompt -> call LLM -> parse -> display -> (critique).

    Args:
        portfolio: Portfolio dictionary (same structure as Task 1).
        api_key: Gemini API key.
        tone: One of 'beginner', 'experienced', 'expert'.
        run_critique: Whether to run the bonus critique step.

    Returns:
        Dictionary with 'explanation' and optionally 'critique'.
    """
    # Step 1: Build the prompt
    user_prompt = build_user_prompt(portfolio, tone=tone)

    logger.info(f"Tone: {tone}")
    logger.info(f"Portfolio: {len(portfolio.get('assets', []))} assets, "
                f"INR {portfolio.get('total_value_inr', 0):,}")

    # Step 2: Call the LLM
    raw_response = call_gemini(SYSTEM_PROMPT, user_prompt, api_key)

    # Step 3: Print raw response (as required by the spec)
    print("\n" + "=" * 74)
    print("  RAW API RESPONSE")
    print("=" * 74)
    print(raw_response)
    print("=" * 74)

    # Step 4: Parse into structured output
    explanation = parse_llm_response(raw_response)

    # Step 5: Print structured output
    print("\n" + "=" * 74)
    print(f"  STRUCTURED PORTFOLIO ANALYSIS  (tone: {tone})")
    print("=" * 74)
    print_explanation(explanation)

    result = {"explanation": explanation}

    # Step 6 (Bonus): Run critique
    if run_critique:
        try:
            critique = critique_explanation(portfolio, explanation, api_key)
            print_critique(critique)
            result["critique"] = critique
        except Exception as e:
            logger.error(f"Critique step failed: {e}")

    return result


# ---------------------------------------------
# Interactive Portfolio Builder
# ---------------------------------------------

def build_portfolio_interactive() -> dict:
    """
    Let the user build a custom portfolio interactively via terminal input.
    This ensures the script is NOT hardcoded to one example.
    """
    print("\n  BUILD YOUR PORTFOLIO")
    print("  " + "-" * 50)

    try:
        total = float(input("  Total portfolio value (INR): "))
        expenses = float(input("  Monthly expenses (INR): "))

        assets = []
        print("\n  Add assets one by one. Type 'done' when finished.")
        print("  " + "-" * 50)

        while True:
            name = input("\n  Asset name (or 'done'): ").strip()
            if name.lower() == "done":
                if not assets:
                    print("  You must add at least one asset.")
                    continue
                break
            alloc = float(input(f"  {name} - allocation (%): "))
            crash = float(input(f"  {name} - expected crash (%, enter positive number): "))
            assets.append({
                "name": name.upper(),
                "allocation_pct": alloc,
                "expected_crash_pct": -abs(crash),
            })
            print(f"  Added {name.upper()}: {alloc}% allocation, -{abs(crash)}% crash")

        # Validate total allocation
        total_alloc = sum(a["allocation_pct"] for a in assets)
        if abs(total_alloc - 100) > 0.01:
            print(f"\n  WARNING: Allocations sum to {total_alloc}%, not 100%")

        return {
            "total_value_inr": total,
            "monthly_expenses_inr": expenses,
            "assets": assets,
        }

    except (ValueError, EOFError, KeyboardInterrupt):
        print("\n  Invalid input. Using sample portfolio instead.")
        return None


def load_portfolio_from_file(filepath: str) -> dict:
    """Load a portfolio from a JSON file."""
    with open(filepath, "r") as f:
        portfolio = json.load(f)

    # Basic validation
    required = ["total_value_inr", "monthly_expenses_inr", "assets"]
    for key in required:
        if key not in portfolio:
            raise ValueError(f"Missing required key: {key}")

    return portfolio


# ---------------------------------------------
# Main
# ---------------------------------------------

# Built-in demo portfolios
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
}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="AI-Powered Portfolio Risk Explainer (Timecell Internship Task 3)"
    )
    parser.add_argument(
        "--interactive", "-i", action="store_true",
        help="Build a custom portfolio interactively"
    )
    parser.add_argument(
        "--file", "-f", type=str, default=None,
        help="Path to a JSON file containing portfolio data"
    )
    parser.add_argument(
        "--tone", "-t", type=str, default="experienced",
        choices=["beginner", "experienced", "expert"],
        help="Tone of the explanation (default: experienced)"
    )
    parser.add_argument(
        "--no-critique", action="store_true",
        help="Skip the bonus critique step"
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Run demo with both built-in sample portfolios"
    )
    args = parser.parse_args()

    # Load API key (env var -> .env file -> interactive prompt)
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from api_key_helper import load_api_key
    api_key = load_api_key()

    print("\n" + "#" * 74)
    print("  TIMECELL - AI-POWERED PORTFOLIO EXPLAINER")
    print("#" * 74)

    run_critique = not args.no_critique

    if args.file:
        # --- Mode 1: Load from JSON file ---
        try:
            portfolio = load_portfolio_from_file(args.file)
            print(f"\n  Loaded portfolio from: {args.file}")
            explain_portfolio(portfolio, api_key, tone=args.tone, run_critique=run_critique)
        except Exception as e:
            print(f"\n  Error loading file: {e}")
            sys.exit(1)

    elif args.interactive:
        # --- Mode 2: Interactive portfolio builder ---
        portfolio = build_portfolio_interactive()
        if portfolio:
            explain_portfolio(portfolio, api_key, tone=args.tone, run_critique=run_critique)

    else:
        # --- Mode 3: Demo with built-in portfolios ---
        print("\n  Running demo with sample portfolios...")
        print("  (Use --interactive or --file to analyse your own portfolio)\n")

        print("-" * 74)
        print("  PORTFOLIO 1: Mixed Aggressive (Beginner Tone)")
        print("-" * 74)
        explain_portfolio(SAMPLE_PORTFOLIOS["aggressive"], api_key,
                          tone="beginner", run_critique=run_critique)

        print("\n\n" + "-" * 74)
        print("  PORTFOLIO 2: Conservative (Expert Tone)")
        print("-" * 74)
        explain_portfolio(SAMPLE_PORTFOLIOS["conservative"], api_key,
                          tone="expert", run_critique=run_critique)

