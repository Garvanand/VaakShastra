"""
Tests for VaakShastra Task Handlers.

Tests response formatting and entity handling.
Actual API calls are not tested here (use eval harness for integration).
"""

from __future__ import annotations

import pytest

from prompts.response_generation import (
    format_mandi_response,
    format_pm_kisan_response,
    format_ration_card_response,
    prepare_response_text,
)


class TestMandiResponse:
    """Test mandi price response formatting."""

    def test_hindi_response(self):
        result = {
            "crop_name": "Gehun",
            "mandi_name": "Indore",
            "modal_price": "2200",
            "min_price": "2100",
            "max_price": "2350",
            "unit": "quintal",
        }
        response = format_mandi_response(result, "hindi")
        assert "Indore" in response
        assert "Gehun" in response
        assert "2200" in response
        assert "rupaye" in response

    def test_marathi_response(self):
        result = {
            "crop_name": "Kanda",
            "mandi_name": "Pune",
            "modal_price": "1500",
            "min_price": "1200",
            "max_price": "1800",
            "unit": "quintal",
        }
        response = format_mandi_response(result, "marathi")
        assert "Pune" in response
        assert "Kanda" in response
        assert "bhaav" in response

    def test_bhojpuri_response(self):
        result = {
            "crop_name": "Gehun",
            "mandi_name": "Varanasi",
            "modal_price": "2000",
            "min_price": "1900",
            "max_price": "2100",
            "unit": "quintal",
        }
        response = format_mandi_response(result, "bhojpuri")
        assert "Varanasi" in response
        assert "bhav" in response


class TestPMKisanResponse:
    """Test PM-KISAN response formatting."""

    def test_eligible_with_payment_info(self):
        result = {
            "status": "eligible",
            "last_payment_amount": 2000,
            "last_payment_date": "March 2024",
            "next_expected_date": "June 2024",
        }
        response = format_pm_kisan_response(result, "hindi")
        assert "PM Kisan" in response
        assert "2000" in response
        assert "March 2024" in response

    def test_not_eligible(self):
        result = {"status": "not_eligible"}
        response = format_pm_kisan_response(result, "hindi")
        assert "nahi mila" in response

    def test_pending(self):
        result = {"status": "pending"}
        response = format_pm_kisan_response(result, "hindi")
        assert "pending" in response


class TestRationCardResponse:
    """Test ration card response formatting."""

    def test_with_card_info(self):
        result = {
            "card_type": "BPL",
            "holder_name": "Ram Kumar",
            "members": "5",
            "entitlement": "25 kg anaj",
        }
        response = format_ration_card_response(result, "hindi")
        assert "BPL" in response
        assert "Ram Kumar" in response

    def test_marathi_response(self):
        result = {
            "card_type": "AAY",
            "holder_name": "Sita Devi",
            "entitlement": "35 kg anaj",
        }
        response = format_ration_card_response(result, "marathi")
        assert "AAY" in response
        assert "Sita Devi" in response


class TestResponseTrimming:
    """Test response text preparation for TTS."""

    def test_short_text_unchanged(self):
        text = "Aaj gehun ka bhav 2200 rupaye hai."
        result = prepare_response_text({"human_readable_response": text}, "mandi_price_query", "hindi")
        assert len(result) <= 300

    def test_long_text_trimmed(self):
        text = "A" * 400
        result = prepare_response_text({"human_readable_response": text}, "mandi_price_query", "hindi")
        assert len(result) <= 310  # Allow small overhead for closing phrase
