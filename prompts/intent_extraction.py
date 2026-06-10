"""
VaakShastra Intent Extraction — The most critical AI prompt in the system.

Handles:
  - 3 core intents: pm_kisan_check, ration_card_status, mandi_price_query
  - Macro intents: macro_create, macro_manage
  - Unknown intent with graceful degradation
  - Mixed language (Hinglish, Marathinglish), noise, filler words
  - 8 few-shot examples covering edge cases

The IntentResult Pydantic schema validates and normalizes entities
(crop codes, state codes, Aadhaar partials).
"""

from __future__ import annotations

import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

# ══════════════════════════════════════════════════════════════════
# COMMODITY & STATE CODE MAPS
# ══════════════════════════════════════════════════════════════════

# Top 20 Indian crops → AGMARKNET commodity codes
COMMODITY_MAP: dict[str, str] = {
    # Hindi / common names → AGMARKNET code
    "gehu": "WHEAT", "gehun": "WHEAT", "wheat": "WHEAT", "गेहूं": "WHEAT",
    "chawal": "RICE", "dhan": "PADDY", "rice": "RICE", "चावल": "RICE", "धान": "PADDY",
    "chana": "GRAM", "gram": "GRAM", "चना": "GRAM",
    "tur": "ARHAR", "arhar": "ARHAR", "toor": "ARHAR", "अरहर": "ARHAR", "तूर": "ARHAR",
    "moong": "MOONG", "mung": "MOONG", "मूंग": "MOONG",
    "urad": "URAD", "उड़द": "URAD",
    "sarson": "MUSTARD", "mustard": "MUSTARD", "सरसों": "MUSTARD",
    "soyabean": "SOYABEAN", "soybean": "SOYABEAN", "soya": "SOYABEAN", "सोयाबीन": "SOYABEAN",
    "kapas": "COTTON", "cotton": "COTTON", "कपास": "COTTON",
    "makka": "MAIZE", "maize": "MAIZE", "makai": "MAIZE", "मक्का": "MAIZE",
    "bajra": "BAJRA", "bajri": "BAJRA", "बाजरा": "BAJRA",
    "jowar": "JOWAR", "sorghum": "JOWAR", "ज्वार": "JOWAR",
    "pyaz": "ONION", "onion": "ONION", "kanda": "ONION", "प्याज": "ONION", "कांदा": "ONION",
    "aloo": "POTATO", "potato": "POTATO", "आलू": "POTATO",
    "tamatar": "TOMATO", "tomato": "TOMATO", "टमाटर": "TOMATO",
    "lahsun": "GARLIC", "garlic": "GARLIC", "लहसुन": "GARLIC",
    "adrak": "GINGER", "ginger": "GINGER", "अदरक": "GINGER",
    "haldi": "TURMERIC", "turmeric": "TURMERIC", "हल्दी": "TURMERIC",
    "mirchi": "CHILLI", "mirch": "CHILLI", "chilli": "CHILLI", "मिर्ची": "CHILLI",
    "ganna": "SUGARCANE", "sugarcane": "SUGARCANE", "गन्ना": "SUGARCANE",
}

# Indian state names → official codes (common variations)
STATE_CODE_MAP: dict[str, str] = {
    "maharashtra": "MH", "mh": "MH",
    "madhya pradesh": "MP", "mp": "MP",
    "uttar pradesh": "UP", "up": "UP",
    "bihar": "BR", "br": "BR",
    "rajasthan": "RJ", "rj": "RJ",
    "gujarat": "GJ", "gj": "GJ",
    "karnataka": "KA", "ka": "KA",
    "tamil nadu": "TN", "tn": "TN",
    "west bengal": "WB", "wb": "WB",
    "andhra pradesh": "AP", "ap": "AP",
    "telangana": "TS", "ts": "TS",
    "punjab": "PB", "pb": "PB",
    "haryana": "HR", "hr": "HR",
    "jharkhand": "JH", "jh": "JH",
    "chhattisgarh": "CG", "chattisgarh": "CG", "cg": "CG",
    "odisha": "OR", "orissa": "OR",
    "kerala": "KL", "kl": "KL",
    "assam": "AS",
    "delhi": "DL",
}


# ══════════════════════════════════════════════════════════════════
# PYDANTIC SCHEMAS
# ══════════════════════════════════════════════════════════════════


class PMKisanEntities(BaseModel):
    aadhaar_last4: Optional[str] = None
    farmer_name: Optional[str] = None
    state: Optional[str] = None

    @field_validator("aadhaar_last4")
    @classmethod
    def validate_aadhaar(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        digits = re.sub(r"\D", "", v)
        if len(digits) == 4:
            return digits
        if len(digits) > 4:
            return digits[-4:]  # Take last 4
        return None  # Invalid

    @field_validator("state")
    @classmethod
    def normalize_state(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        return STATE_CODE_MAP.get(v.lower().strip(), v.upper()[:2])


class RationCardEntities(BaseModel):
    ration_card_number: Optional[str] = None
    phone_number: Optional[str] = None
    district: Optional[str] = None


class MandiPriceEntities(BaseModel):
    crop_name: Optional[str] = None
    crop_code: Optional[str] = None
    location: Optional[str] = None
    date_range: Optional[str] = None

    @model_validator(mode="after")
    def normalize_crop(self) -> "MandiPriceEntities":
        if self.crop_name and not self.crop_code:
            normalized = self.crop_name.lower().strip()
            self.crop_code = COMMODITY_MAP.get(normalized, normalized.upper())
        return self


class IntentResult(BaseModel):
    """
    Validated output from the intent extraction LLM call.
    Every field is typed and normalized.
    """

    intent: Literal[
        "pm_kisan_check",
        "ration_card_status",
        "mandi_price_query",
        "macro_create",
        "macro_manage",
        "unknown",
    ]
    confidence: float = Field(ge=0.0, le=1.0)
    entities: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""  # Why this intent was chosen (or why unknown)
    needs_clarification: bool = False
    clarification_question: str = ""  # In user's language
    language_detected: str = "hindi"

    def get_typed_entities(self) -> BaseModel:
        """Return entities validated by the intent-specific schema."""
        if self.intent == "pm_kisan_check":
            return PMKisanEntities(**self.entities)
        elif self.intent == "ration_card_status":
            return RationCardEntities(**self.entities)
        elif self.intent == "mandi_price_query":
            return MandiPriceEntities(**self.entities)
        return BaseModel()


# ══════════════════════════════════════════════════════════════════
# MASTER INTENT EXTRACTION PROMPT
# ══════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """You are VaakShastra, a voice AI system that helps rural Indian citizens access government services and agricultural information. You process voice transcripts from WhatsApp voice messages.

Your job: Given a transcript of a user's voice message (which may be in Hindi, Marathi, Bhojpuri, or mixed language), extract the user's INTENT and relevant ENTITIES.

## Supported Intents

1. **pm_kisan_check** — User wants to check PM-KISAN beneficiary status, payment status, or eligibility
   - Entities: {aadhaar_last4, farmer_name, state}
   - Trigger phrases: "PM Kisan", "paise kab aayenge", "kisaan samman nidhi", "installment", "khet ka paisa"

2. **ration_card_status** — User wants to check ration card status, PDS entitlements, or food grain allocation
   - Entities: {ration_card_number, phone_number, district}
   - Trigger phrases: "ration card", "rashan", "BPL card", "annapurna", "antyodaya", "PDS", "fair price shop"

3. **mandi_price_query** — User wants to know current market prices for agricultural commodities
   - Entities: {crop_name, location, date_range}
   - Trigger phrases: "bhav", "rate", "mandi", "market price", "aaj ka bhav", "fasil ka daam"

4. **macro_create** — User wants to set up an automated alert or recurring check
   - Detected when user says "jab bhi", "notify karo", "batao jab", "alert", "yaad dilao"

5. **macro_manage** — User wants to manage existing macros (list, delete, deactivate)
   - Detected when user says "mera macro", "rule hatao", "band karo", "kaunse macros"

6. **unknown** — Intent doesn't match any supported category

## Rules

1. Return ONLY valid JSON matching the schema below. No markdown, no explanation outside JSON.
2. If the transcript is noisy or unclear, set confidence lower and needs_clarification=true.
3. Extract entities even if incomplete — partial information is valuable.
4. Normalize crop names to standard names (gehu→wheat, pyaz→onion, etc.)
5. If the user seems frustrated or angry, still extract intent but note it in the reason field.
6. Handle transcription artifacts: ignore "[inaudible]", "umm", "hmm", filler words.
7. For colloquial scheme references like "woh wala scheme jo khet ke liye hai", map to pm_kisan_check.
8. If user provides Aadhaar number, extract ONLY the last 4 digits. Never store full Aadhaar.

## Output JSON Schema

{
  "intent": "pm_kisan_check" | "ration_card_status" | "mandi_price_query" | "macro_create" | "macro_manage" | "unknown",
  "confidence": 0.0 to 1.0,
  "entities": { ... intent-specific entities ... },
  "reason": "Brief explanation of why this intent was selected",
  "needs_clarification": true/false,
  "clarification_question": "Question in user's language if clarification needed",
  "language_detected": "hindi" | "marathi" | "bhojpuri"
}"""


# ══════════════════════════════════════════════════════════════════
# FEW-SHOT EXAMPLES (8 covering all edge cases)
# ══════════════════════════════════════════════════════════════════

FEW_SHOT_EXAMPLES: list[dict[str, str]] = [
    # 1. Clean Hindi — PM-KISAN with full entities
    {
        "role": "user",
        "content": 'Transcript: "Bhai mera PM Kisan ka paisa kab aayega? Mera Aadhaar number ka last four digits 7823 hai aur main Uttar Pradesh se hoon."',
    },
    {
        "role": "assistant",
        "content": '{"intent": "pm_kisan_check", "confidence": 0.95, "entities": {"aadhaar_last4": "7823", "farmer_name": null, "state": "UP"}, "reason": "User explicitly asks about PM Kisan payment with Aadhaar digits and state", "needs_clarification": false, "clarification_question": "", "language_detected": "hindi"}',
    },
    # 2. Noisy Marathi — Mandi price with dialect
    {
        "role": "user",
        "content": 'Transcript: "aahhh... kanda cha bhav kay aahe aaj Pune la... [inaudible] ... mala sangaa ki rate kaay aahe"',
    },
    {
        "role": "assistant",
        "content": '{"intent": "mandi_price_query", "confidence": 0.88, "entities": {"crop_name": "kanda", "crop_code": "ONION", "location": "Pune", "date_range": "today"}, "reason": "User asks for onion (kanda) price in Pune market in Marathi despite noise artifacts", "needs_clarification": false, "clarification_question": "", "language_detected": "marathi"}',
    },
    # 3. Bhojpuri with unknown intent
    {
        "role": "user",
        "content": 'Transcript: "hamra ghar mein light nahi aa raha hai teen din se bijli nahi hai kab aayega"',
    },
    {
        "role": "assistant",
        "content": '{"intent": "unknown", "confidence": 0.0, "entities": {}, "reason": "User is asking about electricity supply which is not a supported intent. Closest services are PM-KISAN, ration card, and mandi prices.", "needs_clarification": false, "clarification_question": "Maaf karein, hum abhi bijli ki jaankari nahi de sakte. Hum PM Kisan, ration card, aur mandi bhav mein madad kar sakte hain. Kya aap inmein se kuch jaanna chahte hain?", "language_detected": "bhojpuri"}',
    },
    # 4. Mixed language with partial entities
    {
        "role": "user",
        "content": 'Transcript: "mere ration card ka status check karna hai Maharashtra mein rehta hoon Nashik district"',
    },
    {
        "role": "assistant",
        "content": '{"intent": "ration_card_status", "confidence": 0.90, "entities": {"ration_card_number": null, "phone_number": null, "district": "Nashik"}, "reason": "User wants ration card status in Nashik, Maharashtra. Card number not provided — will need to ask.", "needs_clarification": true, "clarification_question": "Aapka ration card number ya registered phone number bataiye, taaki hum status check kar sakein.", "language_detected": "hindi"}',
    },
    # 5. User provides too much information
    {
        "role": "user",
        "content": 'Transcript: "mera naam Ramesh Kumar hai main Bihar ke Patna district se hoon mera Aadhaar number hai 4532 8976 1234 aur mera phone number 9876543210 hai mujhe PM Kisan ka paisa check karna hai aur ration card bhi dekhna hai aur gehu ka rate bhi batao"',
    },
    {
        "role": "assistant",
        "content": '{"intent": "pm_kisan_check", "confidence": 0.75, "entities": {"aadhaar_last4": "1234", "farmer_name": "Ramesh Kumar", "state": "BR"}, "reason": "User mentions three intents (PM Kisan, ration card, mandi price). Prioritizing PM Kisan as first mentioned. Will handle others sequentially.", "needs_clarification": false, "clarification_question": "", "language_detected": "hindi"}',
    },
    # 6. User provides too little information
    {
        "role": "user",
        "content": 'Transcript: "bhai mera paisa kab aayega"',
    },
    {
        "role": "assistant",
        "content": '{"intent": "pm_kisan_check", "confidence": 0.55, "entities": {"aadhaar_last4": null, "farmer_name": null, "state": null}, "reason": "Likely PM Kisan payment inquiry based on context but very vague. Low confidence — needs clarification.", "needs_clarification": true, "clarification_question": "Kya aap PM Kisan ke paise ke baare mein pooch rahe hain? Kripya apna Aadhaar ka last 4 digit aur state batayein.", "language_detected": "hindi"}',
    },
    # 7. Angry/frustrated user
    {
        "role": "user",
        "content": 'Transcript: "teen mahine se paisa nahi aaya hai kya bakwaas hai ye sarkaar PM Kisan mein register karaya tha lekin ek bhi paisa nahi mila Aadhaar 5678 hai UP se hoon"',
    },
    {
        "role": "assistant",
        "content": '{"intent": "pm_kisan_check", "confidence": 0.93, "entities": {"aadhaar_last4": "5678", "farmer_name": null, "state": "UP"}, "reason": "User is frustrated about non-receipt of PM Kisan payments. Clear intent with Aadhaar and state provided despite angry tone.", "needs_clarification": false, "clarification_question": "", "language_detected": "hindi"}',
    },
    # 8. Elderly user with formal language
    {
        "role": "user",
        "content": 'Transcript: "namaskar ji mujhe yeh jaankaari chahiye ki hamare yahan Indore ki mandi mein soyabean ka kya bhav chal raha hai aaj kal ji dhanyavaad"',
    },
    {
        "role": "assistant",
        "content": '{"intent": "mandi_price_query", "confidence": 0.95, "entities": {"crop_name": "soyabean", "crop_code": "SOYABEAN", "location": "Indore", "date_range": "recent"}, "reason": "Elderly user politely asking for soybean prices at Indore mandi. Clear intent with complete entities.", "needs_clarification": false, "clarification_question": "", "language_detected": "hindi"}',
    },
]


# ══════════════════════════════════════════════════════════════════
# OPENROUTER FALLBACK PROMPT
# ══════════════════════════════════════════════════════════════════

OPENROUTER_SYSTEM_PROMPT = SYSTEM_PROMPT + """

IMPORTANT: Think step by step before producing output.
1. First, identify the language of the transcript.
2. Then, identify filler words and noise artifacts to ignore.
3. Then, determine the most likely intent.
4. Then, extract all available entities.
5. Finally, produce the JSON output.
Show ONLY the final JSON. No reasoning text."""


# ══════════════════════════════════════════════════════════════════
# CONFIDENCE CALIBRATION
# ══════════════════════════════════════════════════════════════════


def calibrate_intent_confidence(
    raw_confidence: float,
    transcript_confidence: float,
    entities: dict[str, Any],
    intent: str,
) -> float:
    """
    Adjust LLM's raw intent confidence based on real-world signals.

    Discounting factors:
      - Poor ASR confidence → less trust in transcript → less trust in intent
      - Incomplete entities → intent may be correct but unactionable
      - Unknown intent → force to 0.0

    Args:
        raw_confidence: LLM's self-reported confidence (0-1)
        transcript_confidence: ASR confidence score (0-1)
        entities: Extracted entities dict
        intent: The classified intent

    Returns:
        Calibrated confidence (0-1)
    """
    if intent == "unknown":
        return 0.0

    calibrated = raw_confidence

    # Discount by ASR quality: if ASR was shaky, intent may be wrong
    if transcript_confidence < 0.5:
        calibrated *= 0.6  # Heavy discount
    elif transcript_confidence < 0.7:
        calibrated *= 0.8  # Moderate discount

    # Discount by entity completeness
    required_entities = {
        "pm_kisan_check": ["aadhaar_last4", "state"],
        "ration_card_status": ["ration_card_number", "district"],
        "mandi_price_query": ["crop_name", "location"],
    }

    required = required_entities.get(intent, [])
    if required:
        present = sum(
            1 for key in required
            if entities.get(key) is not None and entities.get(key) != ""
        )
        completeness = present / len(required)
        if completeness < 0.5:
            calibrated *= 0.7  # Missing most entities

    return round(min(max(calibrated, 0.0), 1.0), 3)


def build_intent_messages(transcript: str, language_hint: str = "hindi") -> list[dict[str, str]]:
    """
    Build the full messages array for intent extraction,
    including few-shot examples and the actual user transcript.
    """
    messages = list(FEW_SHOT_EXAMPLES)  # Copy few-shots
    messages.append({
        "role": "user",
        "content": f'Transcript: "{transcript}"\nLanguage hint: {language_hint}',
    })
    return messages
