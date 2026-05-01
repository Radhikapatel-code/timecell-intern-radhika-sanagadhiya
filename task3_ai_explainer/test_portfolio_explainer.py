"""
Unit tests for the AI-Powered Portfolio Explainer.

All LLM API calls are mocked -- no API key needed to run tests.
Tests cover prompt construction, response parsing, error handling,
and the critique bonus feature.
"""

import json
import unittest
from unittest.mock import patch, MagicMock

from portfolio_explainer import (
    build_user_prompt,
    build_tone_instruction,
    parse_json_response,
    parse_llm_response,
    explain_portfolio,
)


SAMPLE_PORTFOLIO = {
    "total_value_inr": 10_000_000,
    "monthly_expenses_inr": 80_000,
    "assets": [
        {"name": "BTC",     "allocation_pct": 30, "expected_crash_pct": -80},
        {"name": "NIFTY50", "allocation_pct": 40, "expected_crash_pct": -40},
        {"name": "GOLD",    "allocation_pct": 20, "expected_crash_pct": -15},
        {"name": "CASH",    "allocation_pct": 10, "expected_crash_pct":   0},
    ],
}


class TestPromptBuilding(unittest.TestCase):
    """Tests for prompt construction logic."""

    def test_prompt_contains_portfolio_data(self):
        """The user prompt should include all asset names and allocations."""
        prompt = build_user_prompt(SAMPLE_PORTFOLIO, tone="experienced")

        self.assertIn("BTC", prompt)
        self.assertIn("NIFTY50", prompt)
        self.assertIn("GOLD", prompt)
        self.assertIn("CASH", prompt)
        self.assertIn("30%", prompt)
        self.assertIn("10,000,000", prompt)

    def test_prompt_contains_tone(self):
        """The prompt should include tone-specific instructions."""
        beginner = build_user_prompt(SAMPLE_PORTFOLIO, tone="beginner")
        expert = build_user_prompt(SAMPLE_PORTFOLIO, tone="expert")

        self.assertIn("beginner", beginner.lower())
        self.assertIn("Sharpe ratio", expert)

    def test_tone_instruction_all_tones(self):
        """All three tones should return non-empty instructions."""
        for tone in ["beginner", "experienced", "expert"]:
            instruction = build_tone_instruction(tone)
            self.assertIsInstance(instruction, str)
            self.assertTrue(len(instruction) > 20)

    def test_unknown_tone_falls_back_to_experienced(self):
        """Unknown tone should default to 'experienced'."""
        unknown = build_tone_instruction("alien")
        experienced = build_tone_instruction("experienced")
        self.assertEqual(unknown, experienced)


class TestResponseParsing(unittest.TestCase):
    """Tests for parsing LLM response text into structured data."""

    def test_parse_valid_json(self):
        """Should correctly parse a well-formed JSON response."""
        raw = json.dumps({
            "risk_summary": "This portfolio has moderate risk.",
            "doing_well": "Good diversification across asset classes.",
            "should_change": "Reduce BTC allocation from 30% to under 20%.",
            "verdict": "Aggressive",
        })
        result = parse_llm_response(raw)

        self.assertEqual(result["verdict"], "Aggressive")
        self.assertIn("moderate risk", result["risk_summary"])

    def test_parse_json_with_markdown_fences(self):
        """Should handle JSON wrapped in ```json ... ``` fences."""
        raw = '```json\n{"risk_summary": "Test", "doing_well": "Test", "should_change": "Test", "verdict": "Balanced"}\n```'
        result = parse_llm_response(raw)

        self.assertEqual(result["verdict"], "Balanced")

    def test_parse_json_with_plain_fences(self):
        """Should handle JSON wrapped in plain ``` ... ``` fences."""
        raw = '```\n{"risk_summary": "Test", "doing_well": "Test", "should_change": "Test", "verdict": "Conservative"}\n```'
        result = parse_llm_response(raw)

        self.assertEqual(result["verdict"], "Conservative")

    def test_parse_invalid_json_raises(self):
        """Should raise ValueError for non-JSON responses."""
        with self.assertRaises(ValueError):
            parse_llm_response("This is not JSON at all.")

    def test_parse_missing_keys_raises(self):
        """Should raise ValueError when required keys are missing."""
        raw = json.dumps({"risk_summary": "Test", "verdict": "Balanced"})
        with self.assertRaises(ValueError) as ctx:
            parse_llm_response(raw)
        self.assertIn("missing required keys", str(ctx.exception))

    def test_parse_all_three_verdicts(self):
        """All three valid verdicts should parse without warnings."""
        for verdict in ["Aggressive", "Balanced", "Conservative"]:
            raw = json.dumps({
                "risk_summary": "s",
                "doing_well": "d",
                "should_change": "c",
                "verdict": verdict,
            })
            result = parse_llm_response(raw)
            self.assertEqual(result["verdict"], verdict)


class TestEndToEnd(unittest.TestCase):
    """Integration test with mocked Gemini API."""

    @patch("portfolio_explainer.call_gemini")
    def test_full_pipeline_mocked(self, mock_call):
        """Full pipeline should work end-to-end with a mocked API."""
        mock_response = json.dumps({
            "risk_summary": "Your portfolio carries above-average risk due to 30% BTC.",
            "doing_well": "Smart inclusion of 10% cash as a safety buffer.",
            "should_change": "Consider reducing BTC from 30% to 15%.",
            "verdict": "Aggressive",
        })
        # First call: explanation, Second call: critique
        mock_call.side_effect = [
            mock_response,
            json.dumps({
                "accuracy_score": 8,
                "is_accurate": True,
                "issues": "None found",
                "suggestion": "Could mention correlation between assets.",
            }),
        ]

        result = explain_portfolio(
            SAMPLE_PORTFOLIO,
            api_key="fake-key",
            tone="beginner",
            run_critique=True,
        )

        self.assertEqual(result["explanation"]["verdict"], "Aggressive")
        self.assertIn("critique", result)
        self.assertEqual(result["critique"]["accuracy_score"], 8)

    @patch("portfolio_explainer.call_gemini")
    def test_pipeline_without_critique(self, mock_call):
        """Pipeline should work when critique is disabled."""
        mock_call.return_value = json.dumps({
            "risk_summary": "Low risk portfolio.",
            "doing_well": "Great diversification.",
            "should_change": "Consider adding equities.",
            "verdict": "Conservative",
        })

        result = explain_portfolio(
            SAMPLE_PORTFOLIO,
            api_key="fake-key",
            tone="expert",
            run_critique=False,
        )

        self.assertEqual(result["explanation"]["verdict"], "Conservative")
        self.assertNotIn("critique", result)
        # API should only be called once (no critique)
        mock_call.assert_called_once()


if __name__ == "__main__":
    unittest.main(verbosity=2)
