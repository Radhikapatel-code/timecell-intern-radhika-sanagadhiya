"""
Unit tests for the Live Market Data Fetcher.

Tests cover:
    - Graceful error handling when APIs are unreachable
    - Correct data model structure
    - Table printing with edge cases
    - Fetch orchestration with partial failures
    - yfinance fetcher with mocked responses (NEW)
"""

import unittest
from unittest.mock import patch, MagicMock
from datetime import datetime

import pandas as pd

from market_fetch import (
    AssetPrice,
    fetch_coingecko,
    fetch_yfinance,
    fetch_all_assets,
    print_price_table,
)


class TestAssetPriceModel(unittest.TestCase):
    """Test the AssetPrice dataclass."""

    def test_create_asset_price(self):
        """AssetPrice should store all fields correctly."""
        ap = AssetPrice(
            name="BTC",
            price=62341.20,
            currency="USD",
            timestamp="2025-06-01 10:32:15 IST",
            source="CoinGecko",
        )
        self.assertEqual(ap.name, "BTC")
        self.assertAlmostEqual(ap.price, 62341.20)
        self.assertEqual(ap.currency, "USD")
        self.assertEqual(ap.source, "CoinGecko")


class TestFetchCoingecko(unittest.TestCase):
    """Test CoinGecko fetcher with mocked API responses."""

    @patch("market_fetch.requests.get")
    def test_successful_fetch(self, mock_get):
        """Should parse a valid CoinGecko response correctly."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "bitcoin": {
                "usd": 62341.20,
                "last_updated_at": 1717234335,
            }
        }
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        result = fetch_coingecko("bitcoin", "BTC", "usd")

        self.assertEqual(result.name, "BTC")
        self.assertAlmostEqual(result.price, 62341.20)
        self.assertEqual(result.currency, "USD")
        self.assertEqual(result.source, "CoinGecko")

    @patch("market_fetch.requests.get")
    def test_invalid_response_structure(self, mock_get):
        """Should raise ValueError when coin_id is missing from response."""
        mock_response = MagicMock()
        mock_response.json.return_value = {"not_bitcoin": {}}
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        with self.assertRaises(ValueError):
            fetch_coingecko("bitcoin", "BTC", "usd")

    @patch("market_fetch.requests.get")
    def test_network_error(self, mock_get):
        """Should propagate RequestException on network failure."""
        import requests
        mock_get.side_effect = requests.RequestException("Connection timed out")

        with self.assertRaises(requests.RequestException):
            fetch_coingecko("bitcoin", "BTC", "usd")

    @patch("market_fetch.requests.get")
    def test_missing_currency_in_response(self, mock_get):
        """Should raise ValueError when requested currency is absent from response."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "bitcoin": {"eur": 58000.0}  # USD missing
        }
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        with self.assertRaises(ValueError):
            fetch_coingecko("bitcoin", "BTC", "usd")


class TestFetchYfinance(unittest.TestCase):
    """Test Yahoo Finance fetcher with mocked yfinance responses."""

    @patch("market_fetch.yf.Ticker")
    def test_successful_fetch(self, mock_ticker_cls):
        """Should parse a valid yfinance response and return correct AssetPrice."""
        mock_ticker = MagicMock()
        mock_hist = pd.DataFrame({"Close": [22541.80]})
        mock_ticker.history.return_value = mock_hist
        mock_ticker_cls.return_value = mock_ticker

        result = fetch_yfinance("^NSEI", "NIFTY50", currency="INR")

        self.assertEqual(result.name, "NIFTY50")
        self.assertAlmostEqual(result.price, 22541.80)
        self.assertEqual(result.currency, "INR")
        self.assertEqual(result.source, "Yahoo Finance")

    @patch("market_fetch.yf.Ticker")
    def test_empty_history_raises(self, mock_ticker_cls):
        """Should raise ValueError when yfinance returns an empty DataFrame."""
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = pd.DataFrame()  # Empty
        mock_ticker_cls.return_value = mock_ticker

        with self.assertRaises(ValueError):
            fetch_yfinance("^NSEI", "NIFTY50", currency="INR")

    @patch("market_fetch.yf.Ticker")
    def test_yfinance_exception_propagates(self, mock_ticker_cls):
        """Should propagate unexpected exceptions from yfinance."""
        mock_ticker_cls.side_effect = Exception("yfinance internal error")

        with self.assertRaises(Exception):
            fetch_yfinance("^NSEI", "NIFTY50", currency="INR")

    @patch("market_fetch.yf.Ticker")
    def test_default_currency_is_inr(self, mock_ticker_cls):
        """Default currency parameter should be INR."""
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = pd.DataFrame({"Close": [100.0]})
        mock_ticker_cls.return_value = mock_ticker

        result = fetch_yfinance("GC=F", "GOLD")  # No explicit currency arg
        self.assertEqual(result.currency, "INR")


class TestFetchAllAssets(unittest.TestCase):
    """Test the orchestrator that fetches all assets with error handling."""

    def test_graceful_partial_failure(self):
        """If one fetcher fails, others should still succeed."""

        def good_fetcher(**kwargs):
            name = kwargs.get("display_name", "GOOD")
            return AssetPrice(name, 100.0, "USD", "2025-01-01", "Mock")

        def bad_fetcher(**kwargs):
            raise ConnectionError("API is down")

        assets = [
            {"fetcher": good_fetcher, "kwargs": {"display_name": "GOOD"}},
            {"fetcher": bad_fetcher,  "kwargs": {"display_name": "BAD"}},
            {"fetcher": good_fetcher, "kwargs": {"display_name": "GOOD2"}},
        ]

        results = fetch_all_assets(assets)

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].name, "GOOD")
        self.assertEqual(results[1].name, "GOOD2")

    def test_all_fail_gracefully(self):
        """If all fetchers fail, should return an empty list without crashing."""

        def bad_fetcher(**kwargs):
            raise ValueError("No data")

        assets = [
            {"fetcher": bad_fetcher, "kwargs": {"display_name": "A"}},
            {"fetcher": bad_fetcher, "kwargs": {"display_name": "B"}},
        ]

        results = fetch_all_assets(assets)
        self.assertEqual(len(results), 0)

    def test_empty_asset_list(self):
        """Empty config should return empty results."""
        results = fetch_all_assets([])
        self.assertEqual(len(results), 0)

    def test_requests_exception_caught_gracefully(self):
        """RequestException from a fetcher should be caught, not raised."""
        import requests

        def network_fail(**kwargs):
            raise requests.RequestException("Timeout")

        assets = [{"fetcher": network_fail, "kwargs": {"display_name": "X"}}]
        results = fetch_all_assets(assets)
        self.assertEqual(len(results), 0)


class TestPrintPriceTable(unittest.TestCase):
    """Test table output formatting."""

    def test_prints_without_error(self):
        """Table should print without crashing for valid data."""
        prices = [
            AssetPrice("BTC", 62341.20, "USD", "2025-06-01 10:32:15 IST", "CoinGecko"),
            AssetPrice("NIFTY50", 22541.80, "INR", "2025-06-01 10:32:15 IST", "Yahoo Finance"),
        ]
        print_price_table(prices)

    def test_empty_list_no_crash(self):
        """Empty price list should print a 'no data' message, not crash."""
        print_price_table([])

    def test_single_asset_prints(self):
        """Single asset should print correctly."""
        prices = [AssetPrice("GOLD", 3100.50, "USD/oz", "2025-06-01 10:00:00 IST", "Yahoo Finance")]
        print_price_table(prices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
