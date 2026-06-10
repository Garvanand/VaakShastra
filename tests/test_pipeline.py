"""
Tests for VaakShastra Pipeline.

Tests the LangGraph graph structure and node routing logic.
"""

from __future__ import annotations

import pytest

from vaakshastra.pipeline.graph import (
    check_transcript_confidence,
    check_intent,
    check_task_result,
    check_error,
)


class TestConditionalEdges:
    """Test pipeline routing decisions."""

    def test_high_confidence_routes_to_intent(self):
        state = {"transcript_confidence": 0.85, "error": None}
        assert check_transcript_confidence(state) == "extract_intent"

    def test_low_confidence_routes_to_clarification(self):
        state = {"transcript_confidence": 0.5, "error": None}
        assert check_transcript_confidence(state) == "ask_clarification"

    def test_boundary_confidence_routes_to_clarification(self):
        state = {"transcript_confidence": 0.69, "error": None}
        assert check_transcript_confidence(state) == "ask_clarification"

    def test_exact_threshold_routes_to_intent(self):
        state = {"transcript_confidence": 0.7, "error": None}
        assert check_transcript_confidence(state) == "extract_intent"

    def test_known_intent_routes_to_task(self):
        state = {"intent": "mandi_price_query", "needs_clarification": False, "error": None}
        assert check_intent(state) == "route_task"

    def test_unknown_intent_routes_to_fallback(self):
        state = {"intent": "unknown", "needs_clarification": False, "error": None}
        assert check_intent(state) == "fallback_handler"

    def test_clarification_needed_routes_to_fallback(self):
        state = {"intent": "pm_kisan_check", "needs_clarification": True, "error": None}
        assert check_intent(state) == "fallback_handler"

    def test_task_success_routes_to_response(self):
        state = {"task_error": None, "error": None}
        assert check_task_result(state) == "generate_response"

    def test_task_error_routes_to_error_handler(self):
        state = {"task_error": "API timeout", "error": None}
        assert check_task_result(state) == "graceful_error_response"

    def test_error_state_routes_to_error_handler(self):
        state = {"error": "Something broke"}
        assert check_error(state) == "graceful_error_response"

    def test_no_error_continues(self):
        state = {"error": None}
        assert check_error(state) == "continue"
