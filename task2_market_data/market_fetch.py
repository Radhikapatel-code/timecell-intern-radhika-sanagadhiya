"""
Task 02 - Live Market Data Fetch
Timecell.ai Summer Internship 2025 Technical Assessment

Fetches real-time prices for stocks, indices, and crypto assets using
free public APIs. Displays results in a clean formatted table.

Data Sources:
    - Yahoo Finance (via yfinance)  : Stocks & indices (NIFTY50, GOLD)
    - CoinGecko public API          : Cryptocurrency (BTC, ETH)
"""

import sys
import io
import logging
from datetime import datetime, timezone, timedelta
from dataclasses import dataclass

import requests
import yfinance as yf

# Ensure UTF-8 output on Windows terminals
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')


# ---------------------------------------------
# Logging Setup
# ---------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------
# Data Model
# ---------------------------------------------

@dataclass
class AssetPrice:
    """Holds the fetched price data for a single asset."""
    name: str
    price: float
    currency: str
    timestamp: str
    source: str


# ---------------------------------------------
# Fetchers
# ---------------------------------------------

def fetch_yfinance(ticker: str, display_name: str, currency: str = "INR") -> AssetPrice:
    """
    Fetch current price from Yahoo Finance using yfinance.

    Args:
        ticker: Yahoo Finance ticker symbol (e.g., '^NSEI' for NIFTY50).
        display_name: Human-readable name for display.
        currency: Currency label for the output.

    Returns:
        AssetPrice with the latest available price.

    Raises:
        ValueError: If no price data is available.
    """
    logger.info(f"Fetching {display_name} ({ticker}) from Yahoo Finance...")

    stock = yf.Ticker(ticker)
    hist = stock.history(period="1d")

    if hist.empty:
        raise ValueError(f"No price data returned for {ticker}")

    close_price = float(hist["Close"].iloc[-1])
    ist = timezone(timedelta(hours=5, minutes=30))
    timestamp = datetime.now(ist).strftime("%Y-%m-%d %H:%M:%S IST")

    logger.info(f"  -> {display_name}: {close_price:,.2f} {currency}")
    return AssetPrice(
        name=display_name,
        price=close_price,
        currency=currency,
        timestamp=timestamp,
        source="Yahoo Finance",
    )


def fetch_coingecko(coin_id: str, display_name: str, vs_currency: str = "usd") -> AssetPrice:
    """
    Fetch current price from CoinGecko's free public API (no key required).

    Args:
        coin_id: CoinGecko coin ID (e.g., 'bitcoin', 'ethereum').
        display_name: Human-readable name for display.
        vs_currency: Target currency for the price (default: 'usd').

    Returns:
        AssetPrice with the latest price.

    Raises:
        requests.RequestException: If the API call fails.
        ValueError: If the response doesn't contain expected data.
    """
    logger.info(f"Fetching {display_name} ({coin_id}) from CoinGecko...")

    url = "https://api.coingecko.com/api/v3/simple/price"
    params = {
        "ids": coin_id,
        "vs_currencies": vs_currency,
        "include_last_updated_at": "true",
    }

    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()

    data = response.json()

    if coin_id not in data or vs_currency not in data[coin_id]:
        raise ValueError(f"Unexpected response structure for {coin_id}: {data}")

    price = float(data[coin_id][vs_currency])
    last_updated = data[coin_id].get("last_updated_at")

    if last_updated:
        ist = timezone(timedelta(hours=5, minutes=30))
        dt = datetime.fromtimestamp(last_updated, tz=ist)
        timestamp = dt.strftime("%Y-%m-%d %H:%M:%S IST")
    else:
        ist = timezone(timedelta(hours=5, minutes=30))
        timestamp = datetime.now(ist).strftime("%Y-%m-%d %H:%M:%S IST")

    currency_label = vs_currency.upper()
    logger.info(f"  -> {display_name}: {price:,.2f} {currency_label}")
    return AssetPrice(
        name=display_name,
        price=price,
        currency=currency_label,
        timestamp=timestamp,
        source="CoinGecko",
    )


# ---------------------------------------------
# Asset Configuration
# ---------------------------------------------

# Each asset is defined as a tuple: (fetch_function, kwargs)
# This makes it easy to add/remove assets or swap data sources.

ASSETS_TO_FETCH = [
    {
        "fetcher": fetch_coingecko,
        "kwargs": {"coin_id": "bitcoin", "display_name": "BTC", "vs_currency": "usd"},
    },
    {
        "fetcher": fetch_yfinance,
        "kwargs": {"ticker": "^NSEI", "display_name": "NIFTY50", "currency": "INR"},
    },
    {
        "fetcher": fetch_yfinance,
        "kwargs": {"ticker": "GC=F", "display_name": "GOLD", "currency": "USD/oz"},
    },
]


# ---------------------------------------------
# Orchestrator
# ---------------------------------------------

def fetch_all_assets(assets: list[dict] | None = None) -> list[AssetPrice]:
    """
    Fetch prices for all configured assets.

    Handles errors gracefully: if one fetch fails, logs the error
    and continues with the remaining assets.

    Args:
        assets: List of asset configs. Defaults to ASSETS_TO_FETCH.

    Returns:
        List of successfully fetched AssetPrice objects.
    """
    if assets is None:
        assets = ASSETS_TO_FETCH

    results: list[AssetPrice] = []
    failures: list[str] = []

    for asset_config in assets:
        fetcher = asset_config["fetcher"]
        kwargs = asset_config["kwargs"]
        display_name = kwargs.get("display_name", "Unknown")

        try:
            price = fetcher(**kwargs)
            results.append(price)
        except requests.RequestException as e:
            logger.error(f"NETWORK ERROR fetching {display_name}: {e}")
            failures.append(display_name)
        except ValueError as e:
            logger.error(f"DATA ERROR fetching {display_name}: {e}")
            failures.append(display_name)
        except Exception as e:
            logger.error(f"UNEXPECTED ERROR fetching {display_name}: {type(e).__name__}: {e}")
            failures.append(display_name)

    if failures:
        logger.warning(f"Failed to fetch: {', '.join(failures)}")
    else:
        logger.info("All assets fetched successfully.")

    return results


# ---------------------------------------------
# Display
# ---------------------------------------------

def print_price_table(prices: list[AssetPrice]) -> None:
    """
    Print a clean, formatted table of asset prices to the terminal.

    Matches the expected output format from the problem statement.
    """
    if not prices:
        print("\n  No price data available.\n")
        return

    # Use the timestamp of the first asset for the header
    fetch_time = prices[0].timestamp

    # Column widths
    col_asset = 10
    col_price = 16
    col_currency = 10
    col_source = 16
    total_width = col_asset + col_price + col_currency + col_source + 5  # +5 for separators

    # Header
    print()
    print(f"  Asset Prices -- fetched at {fetch_time}")
    print(f"  +{'-' * col_asset}+{'-' * col_price}+{'-' * col_currency}+{'-' * col_source}+")
    print(f"  |{'Asset':^{col_asset}}|{'Price':^{col_price}}|{'Currency':^{col_currency}}|{'Source':^{col_source}}|")
    print(f"  +{'-' * col_asset}+{'-' * col_price}+{'-' * col_currency}+{'-' * col_source}+")

    # Rows
    for p in prices:
        price_str = f"{p.price:,.2f}"
        print(f"  |{p.name:^{col_asset}}|{price_str:^{col_price}}|{p.currency:^{col_currency}}|{p.source:^{col_source}}|")

    # Footer
    print(f"  +{'-' * col_asset}+{'-' * col_price}+{'-' * col_currency}+{'-' * col_source}+")
    print()


# ---------------------------------------------
# Main
# ---------------------------------------------

if __name__ == "__main__":
    print("\n" + "=" * 58)
    print("  TIMECELL - LIVE MARKET DATA FETCH")
    print("=" * 58)

    prices = fetch_all_assets()
    print_price_table(prices)
