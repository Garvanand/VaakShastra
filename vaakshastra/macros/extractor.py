"""
VaakShastra Macro Extractor — Detect and parse voice macro commands.

Uses Claude to determine if a user's voice message is:
  1. A one-time query (handled normally)
  2. A macro creation request ("jab bhi X ho, mujhe batao")
  3. A macro management command ("mere macros dikha" / "band karo")
"""

from __future__ import annotations

import json
from typing import Any

from loguru import logger

from vaakshastra.llm.client import get_llm_client
from vaakshastra.macros.models import MacroExtractionResult

MACRO_EXTRACTION_PROMPT = """You are VaakShastra's macro detection system. Analyze the user's voice transcript and determine if they want to:

1. CREATE a recurring automation/alert (a "macro")
2. MANAGE existing macros (list, delete, deactivate)
3. Neither — it's a one-time query (not a macro)

## Macro Creation Signals:
- "jab bhi" (whenever), "har din" (every day), "roz" (daily)
- "batao jab" (tell me when), "alert karo" (alert me)
- "notify karo", "yaad dilao" (remind me)
- "agar X ho toh" (if X happens then)
- Price threshold: "jab bhav X se upar/neeche jaaye"

## Macro Management Signals:
- "mere macro" / "mere rules" → list
- "band karo" / "hatao" → deactivate/delete
- "kaunse macros hain" → list

## Output JSON:
{
  "is_macro": true/false,
  "macro_type": "create" | "manage" | null,
  "trigger_type": "price_threshold" | "date_recurring" | "event_based" | null,
  "trigger_config": { ... trigger-specific config ... },
  "action_type": "notify",
  "action_config": {},
  "natural_language_description": "Human-readable description of the macro",
  "confidence": 0.0-1.0,
  "needs_clarification": true/false,
  "clarification_question": "Question in user's language if unclear",
  "management_action": "list" | "delete" | "deactivate" | null
}

## price_threshold trigger_config example:
{"crop_code": "WHEAT", "threshold_price": 2200, "direction": "above", "location": "Indore"}

## date_recurring trigger_config example:
{"schedule": "daily", "query_type": "mandi_price_query", "query_params": {"crop_code": "ONION", "location": "Pune"}}
"""


async def extract_macro_intent(
    transcript: str, language: str = "hindi"
) -> MacroExtractionResult:
    """
    Analyze transcript to detect macro creation/management commands.

    Returns MacroExtractionResult with is_macro=False for normal queries.
    """
    llm = get_llm_client()

    messages = [
        {
            "role": "user",
            "content": f'Transcript: "{transcript}"\nUser language: {language}',
        }
    ]

    try:
        resp = await llm.complete(
            messages=messages,
            system=MACRO_EXTRACTION_PROMPT,
            task_type="macro_extraction",
            use_thinking=True,
            thinking_budget=3000,
            max_tokens=512,
            temperature=0.1,
        )

        content = resp.content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

        result = MacroExtractionResult(**json.loads(content))
        logger.info(
            "Macro extraction | is_macro={} type={} conf={:.2f}",
            result.is_macro, result.macro_type, result.confidence,
        )
        return result

    except Exception as exc:
        logger.warning("Macro extraction failed: {}", exc)
        return MacroExtractionResult(is_macro=False)
