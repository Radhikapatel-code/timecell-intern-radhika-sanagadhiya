# Timecell Intern Technical Test
**Engineering Intern — AI & Fintech | Summer 2025**

---

## 🗂️ Repository Structure

```
timecell-intern/
├── api_key_helper.py              # Shared utility: loads Gemini API key
├── .env.example                   # Copy to .env and add your key
├── task1_portfolio_risk/
│   ├── risk_calculator.py         # Core risk engine + CLI bar chart + dual scenario
│   └── test_risk_calculator.py    # 9 unit tests, all edge cases covered
├── task2_market_data/
│   ├── market_fetch.py            # Live price fetcher (yfinance + CoinGecko)
│   └── test_market_fetch.py       # Mocked API tests
├── task3_ai_explainer/
│   ├── portfolio_explainer.py     # Gemini-powered risk explainer
│   ├── sample_portfolio.json      # Example input (RELIANCE, BTC, GOLD, FD, CASH)
│   └── test_portfolio_explainer.py # Full test suite with mocked Gemini calls
└── task4_open_problem/
    └── portfolio_agent.py         # Conversational AI portfolio advisor
```

---

## ⚙️ Setup

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/timecell-intern-<your-name>.git
cd timecell-intern-<your-name>

# 2. Install all dependencies in one command
pip install -r requirements.txt

# 3. Set your Gemini API key (free at https://aistudio.google.com/apikey)
cp .env.example .env
# Edit .env and paste your key: GEMINI_API_KEY=your-key-here
```

---

## Task 01 — Portfolio Risk Calculator (30 pts)

### How to Run
```bash
cd task1_portfolio_risk
python risk_calculator.py       # Demo with sample portfolio
python -m pytest test_risk_calculator.py -v   # Run all 9 tests
```

### What It Does
Implements `compute_risk_metrics(portfolio)` returning:
- **`post_crash_value`** — total INR value after applying each asset's crash percentage
- **`runway_months`** — post-crash value ÷ monthly expenses
- **`ruin_test`** — `'PASS'` if runway > 12 months, `'FAIL'` otherwise
- **`largest_risk_asset`** — asset with highest `allocation_pct × |crash_pct|` score
- **`concentration_warning`** — `True` if any asset exceeds 40% allocation

### Maths (verified against sample portfolio)
```
BTC    : 10,000,000 × 0.30 × (1 − 0.80) = 600,000
NIFTY50: 10,000,000 × 0.40 × (1 − 0.40) = 2,400,000
GOLD   : 10,000,000 × 0.20 × (1 − 0.15) = 1,700,000
CASH   : 10,000,000 × 0.10 × (1 − 0.00) = 1,000,000
                                 Total  = 5,700,000
Runway = 5,700,000 / 80,000 = 71.25 months → PASS
```

### Bonus Features Implemented
- ✅ **Moderate crash scenario** — `compute_dual_scenario()` applies 50% of each asset's crash magnitude and shows both scenarios side-by-side
- ✅ **CLI bar chart** — `print_allocation_chart()` renders a horizontal `#` bar chart with no external libraries

### Edge Cases Handled
| Scenario | Behaviour |
|---|---|
| Zero monthly expenses | Returns `float('inf')` runway → `PASS` |
| Empty assets list | Returns 0 value, 0 runway, `FAIL` |
| Asset with 0% allocation | Contributes zero to post-crash value |
| All assets crash 100% | Returns 0 value, 0 runway, `FAIL` |
| Exactly 40% allocation | Does NOT trigger warning (spec: `> 40`, not `≥`) |
| Exactly 12 months runway | Returns `FAIL` (spec: `> 12`, not `≥`) |
| Missing dict keys | Graceful defaults via `.get()` |

### AI Tool Usage
I used **Claude (claude.ai)** throughout this task:

1. **Prompt to Claude**: *"Here is the task spec. Before writing any code, explain the maths behind post_crash_value and runway_months step by step."* — Claude walked through the arithmetic which I manually verified before writing a single line.

2. **Edge case discovery**: I asked Claude *"What are all the edge cases a risk calculator like this could encounter?"* — it surfaced zero-expense infinity, empty portfolio, and the boundary test for exactly-12-months that I might have missed.

3. **Test generation**: I used Claude to draft the initial test skeleton, then rewrote each assertion after reasoning through the expected values myself. The `test_runway_exactly_12_months` and `test_concentration_boundary_40_percent` tests came directly from Claude's suggestions.

4. **Code review**: I pasted my `_find_largest_risk_asset` function and asked Claude to critique it. It pointed out that my original `for`-loop approach was fine but the `max()` one-liner was more Pythonic and readable.

**My rule**: I used Claude as a thinking partner and reviewer, not a code generator. Every line I understand and can explain.

---

## Task 02 — Live Market Data Fetch (20 pts)

### How to Run
```bash
cd task2_market_data
python market_fetch.py          # Fetches live BTC, NIFTY50, GOLD prices
python -m pytest test_market_fetch.py -v
```

### What It Fetches
| Asset | Source | Currency |
|---|---|---|
| BTC | CoinGecko public API | USD |
| NIFTY50 | Yahoo Finance (`^NSEI`) | INR |
| GOLD | Yahoo Finance (`GC=F`) | USD/oz |

### Design Decisions
- **CoinGecko for crypto** — No API key required, returns `last_updated_at` UNIX timestamp so the table shows when the price was actually fetched, not when my code ran.
- **yfinance for stocks/indices** — Most reliable free option for NSE data. Uses `history(period="1d")` and takes `Close.iloc[-1]` for the latest available price.
- **`@dataclass` for `AssetPrice`** — Makes the data model explicit and testable without any magic.
- **Fetcher config as a list of dicts** — Adding a fourth asset is a one-liner; no function changes needed.

### Error Handling Strategy
```
RequestException  → NETWORK ERROR logged, asset skipped, others continue
ValueError        → DATA ERROR logged (malformed API response), skipped
Exception         → UNEXPECTED ERROR logged with type, skipped
All fail          → Returns [] — print_price_table handles empty list cleanly
```

### AI Tool Usage
Used Claude to suggest the `@dataclass` approach over a plain `dict` for `AssetPrice`. I had written it as a dict initially; Claude suggested the dataclass makes the schema explicit and makes test assertions more readable (`asset.name` vs `asset["name"]`). I agreed — it's the kind of code I'd want to maintain.

---

## Task 03 — AI-Powered Portfolio Explainer (30 pts)

### How to Run
```bash
cd task3_ai_explainer

# Run demo with two built-in portfolios (requires API key in .env)
python portfolio_explainer.py

# Use a different tone
python portfolio_explainer.py --tone beginner
python portfolio_explainer.py --tone expert

# Analyse a custom portfolio from a JSON file
python portfolio_explainer.py --file sample_portfolio.json

# Interactive portfolio builder
python portfolio_explainer.py --interactive

# Skip the critique step
python portfolio_explainer.py --no-critique

# Run tests (no API key needed — all Gemini calls are mocked)
python -m pytest test_portfolio_explainer.py -v
```

### LLM API Choice: Google Gemini
I used **Google Gemini (gemini-2.0-flash)** via the `google-generativeai` SDK.

**Why Gemini over OpenAI/Claude?**
- Free tier at `aistudio.google.com` is generous enough to run this test multiple times without hitting limits.
- `gemini-2.0-flash` has a large context window — helpful for feeding in structured portfolio data.
- The Python SDK supports a `system_instruction` parameter at model creation, which cleanly separates persona from data (vs. injecting it into the message history).

### Prompt Engineering — What I Tried and Why I Changed It

**v1 — Free-form text prompt:**
```
"Analyse this portfolio and explain its risks..."
```
*Problem*: Output was inconsistent. Sometimes a paragraph, sometimes a bulleted list. Could not parse programmatically.

**v2 — Added JSON schema to the prompt:**
```
"Respond with a JSON object with these exact keys: risk_summary, doing_well, should_change, verdict"
```
*Problem*: Gemini often wrapped the JSON in ` ```json ``` ` markdown fences, breaking `json.loads()`.

**v3 — Added explicit anti-fence instruction:**
```
"Do NOT wrap the JSON in markdown code fences or backticks.
Do NOT include any text before or after the JSON object."
```
*Result*: Clean, parseable JSON ~95% of the time. Added a `parse_json_response()` fallback that strips fences anyway for the remaining 5%.

**v4 — Added tone parameter (bonus):**
The tone instruction is prepended to the user prompt, not the system prompt. This keeps the persona (`SYSTEM_PROMPT`) stable and varies only the communication style per call. Beginner mode uses analogies; expert mode uses precise financial terminology.

**v5 — Pre-computed metrics injected into the prompt:**
LLMs hallucinate numbers. In early testing, Gemini would occasionally compute its own (wrong) crash values instead of using the ones from the portfolio. The fix: run all arithmetic deterministically in Python first (`_compute_metrics_for_prompt()`), then inject the verified numbers directly into the prompt with the instruction "Do not recalculate." This is the same architecture as Task 4 — compute first, explain second. The result is that the LLM's explanation is provably accurate, because it cannot contradict a number we've already computed for it.

### Architecture
```
build_user_prompt(portfolio, tone)  →  SYSTEM_PROMPT + user_prompt
                                    ↓
                          call_gemini(...)
                                    ↓
                          raw_text (printed as-is)
                                    ↓
                      parse_llm_response(raw_text)
                                    ↓
              structured dict {risk_summary, doing_well, should_change, verdict}
                                    ↓
              [BONUS] critique_explanation(...)  → second LLM call reviewing the first
```

### Bonus Features Implemented
- ✅ **Configurable tone** — `--tone beginner/experienced/expert` adjusts vocabulary complexity and explanation depth
- ✅ **AI critique loop** — A second Gemini call acts as a "senior risk analyst" reviewing the first explanation for accuracy (accuracy score, issue detection, improvement suggestion)

---

## Task 04 — The Open Problem (20 pts)

### What I Built: Portfolio Conversation Agent

### How to Run
```bash
cd task4_open_problem
python portfolio_agent.py       # Starts interactive terminal conversation
```

### The Concept
Timecell's note says: *"We built Timecell to run inside Claude Code — a terminal, not a dashboard."*

Most AI portfolio tools work like this: `user question → LLM → answer`. The LLM does its own maths, often hallucinating numbers.

This agent works differently:

```
user question
     ↓
COMPUTE LAYER   — Deterministic Python: crash scenarios, runway, HHI, VaR per asset
     ↓
CONTEXT LAYER   — Converts computed facts into a structured text block
     ↓
REASONING LAYER — LLM explains the real numbers (it cannot make up its own)
     ↓
     answer grounded in verified maths
```

The LLM's job is **only to explain and reason — never to calculate**. This means the numbers are always right, and the language is always natural.

### Features

| Command | What it does |
|---|---|
| Natural question | AI answers grounded in computed portfolio facts |
| `/whatif BTC 15` | **Instantly recomputes all metrics** if you moved BTC to 15%, redistributes the delta proportionally, shows a before/after comparison table. No LLM — pure Python. |
| `/risk` | Shows computed risk dashboard (VaR per asset, ruin test) |
| `/scenario` | Shows mild / moderate / severe crash scenarios side-by-side |
| `/portfolio` | Shows allocation chart + temperature + diversification score |
| `/load aggressive/conservative/yolo` | Switch between sample portfolios |
| `/custom` | Enter your own portfolio values interactively |
| `/help` | Lists all commands and example questions |

### Why This Is Worth Building
The hardest problem in AI-powered finance tools isn't the LLM — it's grounding. An LLM that does its own arithmetic will get it wrong. This architecture guarantees the maths is correct (it's Python) and uses the LLM only for what it's actually good at: natural language explanation, pattern recognition, and "what-if" reasoning.

This is also the pattern Timecell would actually use: `Claude Code + Python computation + structured context feeding`.

### Additional Metrics Beyond Task 1
- **Herfindahl-Hirschman Index (HHI)** — industry-standard diversification measure, normalized to a 0–100 score
- **Portfolio Temperature** — directly references Timecell's own product concept: Cool / Warm / Hot / On Fire based on weighted crash exposure
- **Value at Risk per asset** — shows exactly how many rupees each position would lose in a crash
- **Mild crash (25% magnitude)** — adds a third scenario between moderate and none

---

## 🔑 API Key Setup

```bash
# Option 1: .env file (recommended)
cp .env.example .env
# Edit .env: GEMINI_API_KEY=AIza...

# Option 2: Environment variable
export GEMINI_API_KEY="AIza..."   # Linux/Mac
set GEMINI_API_KEY=AIza...        # Windows

# Option 3: The script will prompt you interactively if neither is set
```

Get a free Gemini API key at [https://aistudio.google.com/apikey](https://aistudio.google.com/apikey)

---

## 🧪 Running All Tests

```bash
# Task 1 — no API key needed
cd task1_portfolio_risk && python -m pytest test_risk_calculator.py -v

# Task 2 — no API key needed (all network calls mocked)
cd task2_market_data && python -m pytest test_market_fetch.py -v

# Task 3 — no API key needed (all Gemini calls mocked)
cd task3_ai_explainer && python -m pytest test_portfolio_explainer.py -v
```

---

## 💭 Hardest Part

The hardest part was Task 3's prompt engineering — specifically making the LLM return clean, parseable JSON consistently without wrapping it in markdown fences. The fix wasn't obvious: I had to be extremely explicit in the system prompt ("Do NOT wrap in markdown code fences") AND add a defensive stripping step in `parse_json_response()` for the cases where Gemini ignored the instruction anyway. This taught me that good prompt engineering is really about defensive design: assume the model will misbehave and build the parser to handle it.

The second hardest part was deciding what to build for Task 4. The "open problem" format is genuinely hard because there's no wrong answer, which means there's no floor to stand on. I kept asking myself: *what would actually be useful to the first engineer at Timecell?* A conversational agent that computes before it speaks felt like the honest answer — because the biggest risk in AI-powered finance isn't bad language, it's bad maths.
