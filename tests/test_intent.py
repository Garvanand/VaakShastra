"""
Tests for VaakShastra Intent Extraction.

Tests the prompt engineering, entity normalization, and confidence calibration.
These run without external API calls (mock LLM responses).
"""

from __future__ import annotations

import json
import pytest

from prompts.intent_extraction import (
    COMMODITY_MAP,
    STATE_CODE_MAP,
    IntentResult,
    MandiPriceEntities,
    PMKisanEntities,
    calibrate_intent_confidence,
)


class TestIntentResult:
    """Test IntentResult Pydantic model validation."""

    def test_valid_pm_kisan_intent(self):
        result = IntentResult(
            intent="pm_kisan_check",
            confidence=0.9,
            entities={"aadhaar_last4": "5678", "state": "UP"},
            reason="User asked about PM Kisan",
        )
        assert result.intent == "pm_kisan_check"
        assert result.confidence == 0.9

    def test_valid_mandi_intent(self):
        result = IntentResult(
            intent="mandi_price_query",
            confidence=0.85,
            entities={"crop_name": "gehun", "location": "Indore"},
        )
        assert result.intent == "mandi_price_query"

    def test_unknown_intent(self):
        result = IntentResult(
            intent="unknown", confidence=0.0,
            reason="Electricity query not supported",
        )
        assert result.intent == "unknown"

    def test_confidence_bounds(self):
        result = IntentResult(intent="unknown", confidence=0.0)
        assert result.confidence >= 0.0
        assert result.confidence <= 1.0


class TestEntityNormalization:
    """Test entity normalization validators."""

    def test_aadhaar_last4_valid(self):
        entities = PMKisanEntities(aadhaar_last4="5678")
        assert entities.aadhaar_last4 == "5678"

    def test_aadhaar_full_number_extracts_last4(self):
        entities = PMKisanEntities(aadhaar_last4="453289761234")
        assert entities.aadhaar_last4 == "1234"

    def test_aadhaar_invalid_returns_none(self):
        entities = PMKisanEntities(aadhaar_last4="12")
        assert entities.aadhaar_last4 is None

    def test_state_normalization(self):
        entities = PMKisanEntities(state="maharashtra")
        assert entities.state == "MH"

    def test_state_code_passthrough(self):
        entities = PMKisanEntities(state="UP")
        assert entities.state == "UP"

    def test_crop_code_normalization(self):
        entities = MandiPriceEntities(crop_name="gehun")
        assert entities.crop_code == "WHEAT"

    def test_crop_code_hindi(self):
        entities = MandiPriceEntities(crop_name="pyaz")
        assert entities.crop_code == "ONION"

    def test_crop_code_unknown(self):
        entities = MandiPriceEntities(crop_name="randomcrop")
        assert entities.crop_code == "RANDOMCROP"  # Uppercased passthrough


class TestConfidenceCalibration:
    """Test the confidence calibration function."""

    def test_unknown_intent_always_zero(self):
        result = calibrate_intent_confidence(0.9, 0.95, {}, "unknown")
        assert result == 0.0

    def test_high_asr_confidence_no_discount(self):
        result = calibrate_intent_confidence(0.9, 0.95, {"aadhaar_last4": "1234", "state": "UP"}, "pm_kisan_check")
        assert result >= 0.85  # Minimal discount

    def test_low_asr_confidence_heavy_discount(self):
        result = calibrate_intent_confidence(0.9, 0.4, {"aadhaar_last4": "1234"}, "pm_kisan_check")
        assert result < 0.6  # Heavy discount for poor ASR

    def test_missing_entities_discount(self):
        full = calibrate_intent_confidence(0.9, 0.9, {"aadhaar_last4": "1234", "state": "UP"}, "pm_kisan_check")
        empty = calibrate_intent_confidence(0.9, 0.9, {}, "pm_kisan_check")
        assert empty < full  # Missing entities → lower confidence


class TestCommodityMap:
    """Test that commodity map covers key Indian crops."""

    def test_wheat_variants(self):
        assert COMMODITY_MAP["gehu"] == "WHEAT"
        assert COMMODITY_MAP["gehun"] == "WHEAT"
        assert COMMODITY_MAP["wheat"] == "WHEAT"

    def test_onion_variants(self):
        assert COMMODITY_MAP["pyaz"] == "ONION"
        assert COMMODITY_MAP["kanda"] == "ONION"
        assert COMMODITY_MAP["onion"] == "ONION"

    def test_minimum_coverage(self):
        # Must cover at least top 15 crops
        expected_codes = {"WHEAT", "RICE", "GRAM", "ARHAR", "MOONG", "URAD",
                          "MUSTARD", "SOYABEAN", "COTTON", "MAIZE", "BAJRA",
                          "ONION", "POTATO", "TOMATO", "SUGARCANE"}
        actual_codes = set(COMMODITY_MAP.values())
        assert expected_codes.issubset(actual_codes)


class TestStateCodeMap:
    """Test state code normalization."""

    def test_maharashtra(self):
        assert STATE_CODE_MAP["maharashtra"] == "MH"

    def test_uttar_pradesh(self):
        assert STATE_CODE_MAP["uttar pradesh"] == "UP"

    def test_bihar(self):
        assert STATE_CODE_MAP["bihar"] == "BR"

    def test_minimum_coverage(self):
        # Must cover top 10 agricultural states
        expected = {"MH", "MP", "UP", "BR", "RJ", "GJ", "KA", "PB", "HR"}
        actual = set(STATE_CODE_MAP.values())
        assert expected.issubset(actual)
