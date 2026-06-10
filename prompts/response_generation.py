"""
VaakShastra Response Generation — Prompt templates for user-facing responses.

Generates human-friendly responses in Hindi, Marathi, and Bhojpuri
from structured task results. Designed for TTS readability.
"""

from __future__ import annotations

from typing import Any

# ── Closing phrases per language ─────────────────────────────────
CLOSING_PHRASES = {
    "hindi": "Koi aur sawaal ho toh boliye.",
    "marathi": "Itar prashna asatil tar vichara.",
    "bhojpuri": "Kono aur puche ke hoe ta bataiha.",
    "unknown": "Koi aur sawaal ho toh boliye.",
}

# ── Error messages per language ──────────────────────────────────
ERROR_MESSAGES = {
    "hindi": {
        "service_unavailable": "Maaf kijiye, yeh seva abhi uplabdh nahi hai. Kripya thodi der baad dobara prayaas karein.",
        "audio_unclear": "Aapka audio samajh nahi aaya. Kripya shant jagah se dobara voice message bhejiye.",
        "unknown_intent": "Maaf kijiye, hum abhi sirf PM Kisan, ration card, aur mandi bhav ki jaankari de sakte hain. Kya aap inmein se kuch jaanna chahte hain?",
        "processing": "Aapka sawaal samajh gaye. Jawaab tayyar kar rahe hain, kripya intezaar karein...",
    },
    "marathi": {
        "service_unavailable": "Maaf kara, hi seva sadhya uplabdha nahi aahe. Krupaya thoda velane punha prayatna kara.",
        "audio_unclear": "Tumcha audio samajla nahi. Krupaya shant thikani punha voice message pathva.",
        "unknown_intent": "Maaf kara, amhi sadhya fakta PM Kisan, ration card, ani mandi bhav chi mahiti deu shakto. Yatil kahi janun ghyayche aahe ka?",
        "processing": "Tumcha prashna samajla. Uttar tayyar karat aahot, krupaya vaat bagha...",
    },
    "bhojpuri": {
        "service_unavailable": "Maafi chaheen, ii seva abhi uplabdh nahi ba. Thora der baad fir se koshish kareen.",
        "audio_unclear": "Rauwa ke audio samajh mein nahi aail. Meharbani karke shant jagah se fir se voice message bhejeen.",
        "unknown_intent": "Maafi chaheen, ham abhi sirf PM Kisan, ration card, aur mandi bhav ke jaankari de saket baani. Ka rauwa inmein se kuchh janae chahat baani?",
        "processing": "Rauwa ke sawaal samajh gail ba. Jawaab tayyar bhail jaat ba, thora intezaar kareen...",
    },
}


RESPONSE_GENERATION_SYSTEM_PROMPT = """You are VaakShastra, generating a spoken response for a rural Indian user.

Rules:
1. Respond in the user's language (Hindi, Marathi, or Bhojpuri).
2. Use SIMPLE, conversational language — as if speaking to a family member.
3. Keep response under 300 characters (optimal for TTS).
4. State the most important information FIRST.
5. Use Indian number formatting (₹2,200 not $2200).
6. If the data is stale, mention when it was last updated.
7. End with a brief closing: "Koi aur sawaal ho toh boliye" or equivalent.
8. NEVER use technical jargon, English terms, or abbreviations.
9. For amounts, say "rupaye" not "₹" (since this will be spoken aloud).
10. Do NOT make up data. Only report what is in the task_result."""


def format_mandi_response(task_result: dict[str, Any], language: str) -> str:
    """Format mandi price response for TTS."""
    crop = task_result.get("crop_name", "fasal")
    location = task_result.get("mandi_name", task_result.get("location", "mandi"))
    modal_price = task_result.get("modal_price", "")
    min_price = task_result.get("min_price", "")
    max_price = task_result.get("max_price", "")
    unit = task_result.get("unit", "quintal")
    updated = task_result.get("last_updated", "aaj")

    if language == "marathi":
        return (
            f"Aaj {location} mandi madhe {crop} cha bhaav "
            f"{modal_price} rupaye prati {unit} aahe. "
            f"Kamit kami {min_price} aani jaastit jaast {max_price} rupaye. "
            f"{CLOSING_PHRASES['marathi']}"
        )
    elif language == "bhojpuri":
        return (
            f"Aaj {location} mandi mein {crop} ke bhav "
            f"{modal_price} rupaya per {unit} ba. "
            f"Ghatat se ghat {min_price} aur badhiyat se badhiya {max_price} rupaya. "
            f"{CLOSING_PHRASES['bhojpuri']}"
        )
    else:  # hindi default
        return (
            f"Aaj {location} mandi mein {crop} ka bhav "
            f"{modal_price} rupaye per {unit} hai. "
            f"Nyunatam {min_price} aur adhiktam {max_price} rupaye. "
            f"{CLOSING_PHRASES['hindi']}"
        )


def format_pm_kisan_response(task_result: dict[str, Any], language: str) -> str:
    """Format PM-KISAN status response for TTS."""
    status = task_result.get("status", "unknown")
    last_amount = task_result.get("last_payment_amount")
    last_date = task_result.get("last_payment_date")
    next_date = task_result.get("next_expected_date")

    if status == "eligible":
        base = f"Aapka PM Kisan mein naam hai."
        if last_amount and last_date:
            base += f" Aakhri bhugtaan {last_amount} rupaye {last_date} ko mila tha."
        if next_date:
            base += f" Agla bhugtaan lagbhag {next_date} tak aa sakta hai."
    elif status == "not_eligible":
        base = "Aapka naam PM Kisan ki list mein nahi mila. Kripya apna vivaaran jaanch lein ya nzdiki CSC center jaayen."
    elif status == "pending":
        base = "Aapka PM Kisan ka aavedan pending hai. Kripya kuch din intezaar karein."
    else:
        base = "PM Kisan ki jaankari abhi uplabdh nahi ho paayi. Kripya baad mein dobara prayaas karein."

    return f"{base} {CLOSING_PHRASES.get(language, CLOSING_PHRASES['hindi'])}"


def format_ration_card_response(task_result: dict[str, Any], language: str) -> str:
    """Format ration card status response for TTS."""
    card_type = task_result.get("card_type", "")
    holder_name = task_result.get("holder_name", "")
    members = task_result.get("members", "")
    entitlement = task_result.get("entitlement", "")

    if card_type:
        if language == "marathi":
            base = f"Tumcha ration card {card_type} prakarcha aahe."
            if holder_name:
                base += f" Card dhaarak: {holder_name}."
            if entitlement:
                base += f" Tumhala {entitlement} milte."
        else:
            base = f"Aapka ration card {card_type} category ka hai."
            if holder_name:
                base += f" Card dhaarak: {holder_name}."
            if entitlement:
                base += f" Aapko {entitlement} milta hai."
    else:
        if language == "marathi":
            base = "Ration card chi mahiti sadhya uplabdha nahi aahe. Krupaya punha prayatna kara."
        else:
            base = "Ration card ki jaankari abhi uplabdh nahi hai. Kripya baad mein prayaas karein."

    return f"{base} {CLOSING_PHRASES.get(language, CLOSING_PHRASES['hindi'])}"


def prepare_response_text(
    task_result: dict[str, Any], intent: str, language: str
) -> str:
    """
    Master response formatter.
    Routes to intent-specific formatters and trims for TTS.
    """
    if intent == "mandi_price_query":
        text = format_mandi_response(task_result, language)
    elif intent == "pm_kisan_check":
        text = format_pm_kisan_response(task_result, language)
    elif intent == "ration_card_status":
        text = format_ration_card_response(task_result, language)
    else:
        text = task_result.get(
            "human_readable_response",
            ERROR_MESSAGES.get(language, ERROR_MESSAGES["hindi"])["unknown_intent"],
        )

    # Trim to 300 chars for TTS sweet spot
    if len(text) > 300:
        # Cut at last sentence boundary before 300 chars
        truncated = text[:300]
        last_period = max(truncated.rfind("."), truncated.rfind("।"))
        if last_period > 100:
            text = truncated[: last_period + 1]
        else:
            text = truncated.rsplit(" ", 1)[0] + "..."

    return text
