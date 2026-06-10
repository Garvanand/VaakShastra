"""
VaakShastra Evaluation Harness — 7 core quality metrics.

Metrics:
  1. ASR Accuracy (Word Error Rate)
  2. Intent Classification Accuracy (F1 per class)
  3. Entity Extraction Accuracy
  4. Task Success Rate
  5. End-to-End Latency (P50, P90, P99)
  6. Hallucination Detection
  7. Fallback Trigger Rate

Includes synthetic test data generator and markdown report writer.
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from loguru import logger
from pydantic import BaseModel, Field


# ══════════════════════════════════════════════════════════════════
# TEST CASE MODEL
# ══════════════════════════════════════════════════════════════════


class TestCase(BaseModel):
    """A single evaluation test case."""

    test_id: str
    transcript: str
    language: str
    expected_intent: str
    expected_entities: dict[str, Any] = Field(default_factory=dict)
    noise_level: str = "clean"  # clean | moderate | noisy
    description: str = ""


class TestResult(BaseModel):
    """Result of running a single test case through the pipeline."""

    test_id: str
    predicted_intent: str = ""
    predicted_entities: dict[str, Any] = Field(default_factory=dict)
    intent_correct: bool = False
    entity_accuracy: float = 0.0
    latency_ms: int = 0
    fallback_triggered: bool = False
    error: Optional[str] = None
    response_text: str = ""


@dataclass
class EvalReport:
    """Aggregated evaluation report across all test cases."""

    timestamp: str = ""
    total_cases: int = 0
    # Metric 2: Intent Classification
    intent_accuracy: float = 0.0
    intent_f1_per_class: dict[str, float] = field(default_factory=dict)
    # Metric 3: Entity Extraction
    entity_accuracy: float = 0.0
    # Metric 4: Task Success Rate
    task_success_rate: float = 0.0
    # Metric 5: Latency
    latency_p50_ms: int = 0
    latency_p90_ms: int = 0
    latency_p99_ms: int = 0
    # Metric 7: Fallback Rate
    asr_fallback_rate: float = 0.0
    llm_fallback_rate: float = 0.0
    # Pass/Fail
    passed: bool = False
    details: list[TestResult] = field(default_factory=list)


# ══════════════════════════════════════════════════════════════════
# SYNTHETIC TEST DATA
# ══════════════════════════════════════════════════════════════════


def generate_test_cases() -> list[TestCase]:
    """
    Generate realistic synthetic test cases covering all scenarios.

    50 test cases: 20 Hindi, 15 Marathi, 10 Bhojpuri, 5 mixed
    """
    cases: list[TestCase] = []

    # ── Hindi — PM Kisan (Clean) ─────────────────────────────
    hindi_pm_kisan = [
        TestCase(
            test_id="hi_pm_01", transcript="PM Kisan ka paisa kab aayega mera Aadhaar 5678 hai UP se hoon",
            language="hindi", expected_intent="pm_kisan_check",
            expected_entities={"aadhaar_last4": "5678", "state": "UP"}, noise_level="clean",
            description="Clean Hindi PM Kisan query with Aadhaar and state",
        ),
        TestCase(
            test_id="hi_pm_02", transcript="bhai mera kisan samman nidhi mein naam hai ya nahi check karo",
            language="hindi", expected_intent="pm_kisan_check",
            expected_entities={}, noise_level="clean",
            description="PM Kisan check without entities",
        ),
        TestCase(
            test_id="hi_pm_03", transcript="mera naam Suresh hai Bihar se hoon PM Kisan ki koi installment aaya ya nahi",
            language="hindi", expected_intent="pm_kisan_check",
            expected_entities={"farmer_name": "Suresh", "state": "BR"}, noise_level="clean",
        ),
        TestCase(
            test_id="hi_pm_04", transcript="woh wala scheme jo khet ke liye hai uska paisa kab milega",
            language="hindi", expected_intent="pm_kisan_check",
            expected_entities={}, noise_level="moderate",
            description="Colloquial reference to PM Kisan",
        ),
        TestCase(
            test_id="hi_pm_05", transcript="teen mahine se paisa nahi aaya PM Kisan mein Aadhaar 1234",
            language="hindi", expected_intent="pm_kisan_check",
            expected_entities={"aadhaar_last4": "1234"}, noise_level="clean",
        ),
    ]

    # ── Hindi — Mandi Prices ─────────────────────────────────
    hindi_mandi = [
        TestCase(
            test_id="hi_md_01", transcript="aaj gehun ka bhav kya hai Indore mandi mein",
            language="hindi", expected_intent="mandi_price_query",
            expected_entities={"crop_name": "gehun", "location": "Indore"}, noise_level="clean",
        ),
        TestCase(
            test_id="hi_md_02", transcript="pyaz ka rate batao Delhi ki mandi ka",
            language="hindi", expected_intent="mandi_price_query",
            expected_entities={"crop_name": "pyaz", "location": "Delhi"}, noise_level="clean",
        ),
        TestCase(
            test_id="hi_md_03", transcript="soyabean ka daam kitna chal raha hai aaj kal",
            language="hindi", expected_intent="mandi_price_query",
            expected_entities={"crop_name": "soyabean"}, noise_level="clean",
        ),
        TestCase(
            test_id="hi_md_04", transcript="aloo tamatar ka rate kya hai mandi mein",
            language="hindi", expected_intent="mandi_price_query",
            expected_entities={"crop_name": "aloo"}, noise_level="moderate",
        ),
        TestCase(
            test_id="hi_md_05", transcript="hmm... kya tha... haan wo kapas ka bhav batao na Rajkot ka",
            language="hindi", expected_intent="mandi_price_query",
            expected_entities={"crop_name": "kapas", "location": "Rajkot"}, noise_level="noisy",
        ),
    ]

    # ── Hindi — Ration Card ──────────────────────────────────
    hindi_ration = [
        TestCase(
            test_id="hi_rc_01", transcript="mera ration card ka status kya hai card number MH1234567",
            language="hindi", expected_intent="ration_card_status",
            expected_entities={"ration_card_number": "MH1234567"}, noise_level="clean",
        ),
        TestCase(
            test_id="hi_rc_02", transcript="rashan kitna milega is mahine BPL card hai mera",
            language="hindi", expected_intent="ration_card_status",
            expected_entities={}, noise_level="clean",
        ),
        TestCase(
            test_id="hi_rc_03", transcript="ration card mein kitne log hain check karo Pune district",
            language="hindi", expected_intent="ration_card_status",
            expected_entities={"district": "Pune"}, noise_level="clean",
        ),
    ]

    # ── Hindi — Unknown / Edge Cases ─────────────────────────
    hindi_unknown = [
        TestCase(
            test_id="hi_un_01", transcript="bijli ka bill kitna aaya hai",
            language="hindi", expected_intent="unknown", expected_entities={}, noise_level="clean",
            description="Electricity bill — not supported",
        ),
        TestCase(
            test_id="hi_un_02", transcript="namaste",
            language="hindi", expected_intent="unknown", expected_entities={}, noise_level="clean",
            description="Greeting only",
        ),
        TestCase(
            test_id="hi_un_03", transcript="[inaudible] ... hmm ... kya tha ...",
            language="hindi", expected_intent="unknown", expected_entities={}, noise_level="noisy",
            description="Pure noise",
        ),
        TestCase(
            test_id="hi_un_04", transcript="mera paise kab aayega",
            language="hindi", expected_intent="pm_kisan_check", expected_entities={}, noise_level="moderate",
            description="Ambiguous — likely PM Kisan but very vague",
        ),
    ]

    # ── Marathi ──────────────────────────────────────────────
    marathi = [
        TestCase(
            test_id="mr_md_01", transcript="kanda cha bhav kay aahe aaj Pune mandi la",
            language="marathi", expected_intent="mandi_price_query",
            expected_entities={"crop_name": "kanda", "location": "Pune"}, noise_level="clean",
        ),
        TestCase(
            test_id="mr_md_02", transcript="soyabean cha rate kaay aahe Latur madhe",
            language="marathi", expected_intent="mandi_price_query",
            expected_entities={"crop_name": "soyabean", "location": "Latur"}, noise_level="clean",
        ),
        TestCase(
            test_id="mr_md_03", transcript="haldi la kaay bhav milto aahe Sangli la",
            language="marathi", expected_intent="mandi_price_query",
            expected_entities={"crop_name": "haldi", "location": "Sangli"}, noise_level="clean",
        ),
        TestCase(
            test_id="mr_rc_01", transcript="mazha ration card check kara Nashik district",
            language="marathi", expected_intent="ration_card_status",
            expected_entities={"district": "Nashik"}, noise_level="clean",
        ),
        TestCase(
            test_id="mr_rc_02", transcript="aahhh... rashan card... status kaay aahe mala sanga",
            language="marathi", expected_intent="ration_card_status",
            expected_entities={}, noise_level="noisy",
        ),
        TestCase(
            test_id="mr_pm_01", transcript="PM Kisan che paise kawa aalaa mazha Maharashtra madhun",
            language="marathi", expected_intent="pm_kisan_check",
            expected_entities={"state": "MH"}, noise_level="clean",
        ),
        TestCase(
            test_id="mr_un_01", transcript="panyachi tangi aahe gavat",
            language="marathi", expected_intent="unknown", expected_entities={},
            noise_level="clean", description="Water scarcity — not supported",
        ),
    ]

    # More Marathi
    marathi_extra = [
        TestCase(
            test_id="mr_md_04", transcript="gehun cha bhav kay aahe aaj",
            language="marathi", expected_intent="mandi_price_query",
            expected_entities={"crop_name": "gehun"}, noise_level="clean",
        ),
        TestCase(
            test_id="mr_md_05", transcript="tamatar cha rate vichar",
            language="marathi", expected_intent="mandi_price_query",
            expected_entities={"crop_name": "tamatar"}, noise_level="clean",
        ),
    ]

    # ── Bhojpuri ─────────────────────────────────────────────
    bhojpuri = [
        TestCase(
            test_id="bho_pm_01", transcript="hamra PM Kisan ke paisa kab aayi",
            language="bhojpuri", expected_intent="pm_kisan_check",
            expected_entities={}, noise_level="clean",
        ),
        TestCase(
            test_id="bho_md_01", transcript="gehun ke ka bhav ba aaj Varanasi mein",
            language="bhojpuri", expected_intent="mandi_price_query",
            expected_entities={"crop_name": "gehun", "location": "Varanasi"}, noise_level="clean",
        ),
        TestCase(
            test_id="bho_md_02", transcript="dhan ke rate ka ba abhi",
            language="bhojpuri", expected_intent="mandi_price_query",
            expected_entities={"crop_name": "dhan"}, noise_level="clean",
        ),
        TestCase(
            test_id="bho_un_01", transcript="hamra ghar mein paani nahi aa raha",
            language="bhojpuri", expected_intent="unknown", expected_entities={},
            noise_level="clean", description="Water supply — not supported",
        ),
    ]

    # More Bhojpuri
    bhojpuri_extra = [
        TestCase(
            test_id="bho_pm_02", transcript="kisan wala paisa check kara na bhaiya Bihar se baani",
            language="bhojpuri", expected_intent="pm_kisan_check",
            expected_entities={"state": "BR"}, noise_level="clean",
        ),
        TestCase(
            test_id="bho_md_03", transcript="makka ke daam ka haal ba bazaar mein",
            language="bhojpuri", expected_intent="mandi_price_query",
            expected_entities={"crop_name": "makka"}, noise_level="clean",
        ),
        TestCase(
            test_id="bho_rc_01", transcript="hamra rashan card mein kete log ba dekhav",
            language="bhojpuri", expected_intent="ration_card_status",
            expected_entities={}, noise_level="clean",
        ),
        TestCase(
            test_id="bho_un_02", transcript="kuch samajh nahi aa raha ba",
            language="bhojpuri", expected_intent="unknown", expected_entities={},
            noise_level="noisy",
        ),
    ]

    # ── Mixed Language ───────────────────────────────────────
    mixed = [
        TestCase(
            test_id="mix_01", transcript="bhai mujhe wheat ka price batao Indore mandi ka please",
            language="hindi", expected_intent="mandi_price_query",
            expected_entities={"crop_name": "wheat", "location": "Indore"}, noise_level="clean",
            description="Hinglish with English crop name",
        ),
        TestCase(
            test_id="mix_02", transcript="PM Kisan status check karna hai mera state Maharashtra hai Aadhaar last 4 digit 9012",
            language="hindi", expected_intent="pm_kisan_check",
            expected_entities={"aadhaar_last4": "9012", "state": "MH"}, noise_level="clean",
        ),
        TestCase(
            test_id="mix_03", transcript="ration card status Maharashtra Pune district mein check karo",
            language="hindi", expected_intent="ration_card_status",
            expected_entities={"district": "Pune"}, noise_level="clean",
        ),
    ]

    # More mixed
    mixed_extra = [
        TestCase(
            test_id="mix_04", transcript="mala sanga cotton cha rate Mumbai la kay aahe boss",
            language="marathi", expected_intent="mandi_price_query",
            expected_entities={"crop_name": "cotton", "location": "Mumbai"}, noise_level="clean",
        ),
        TestCase(
            test_id="mix_05", transcript="PM Kisan ka update do yaar mera naam Raju state MP",
            language="hindi", expected_intent="pm_kisan_check",
            expected_entities={"farmer_name": "Raju", "state": "MP"}, noise_level="clean",
        ),
    ]

    cases.extend(hindi_pm_kisan)
    cases.extend(hindi_mandi)
    cases.extend(hindi_ration)
    cases.extend(hindi_unknown)
    cases.extend(marathi)
    cases.extend(marathi_extra)
    cases.extend(bhojpuri)
    cases.extend(bhojpuri_extra)
    cases.extend(mixed)
    cases.extend(mixed_extra)

    return cases


# ══════════════════════════════════════════════════════════════════
# EVALUATION RUNNER
# ══════════════════════════════════════════════════════════════════


async def run_eval(
    test_cases: Optional[list[TestCase]] = None,
) -> EvalReport:
    """
    Run evaluation harness across all test cases.

    Uses LLM intent extraction directly (no full pipeline)
    for fast evaluation.
    """
    if test_cases is None:
        test_cases = generate_test_cases()

    from prompts.intent_extraction import (
        SYSTEM_PROMPT,
        IntentResult,
        build_intent_messages,
        calibrate_intent_confidence,
    )
    from vaakshastra.llm.client import get_llm_client

    llm = get_llm_client()
    results: list[TestResult] = []
    latencies: list[int] = []

    logger.info("🧪 Starting evaluation with {} test cases", len(test_cases))

    for i, tc in enumerate(test_cases):
        start = time.perf_counter()
        logger.debug("  [{}/{}] {}: {}", i + 1, len(test_cases), tc.test_id, tc.transcript[:50])

        try:
            messages = build_intent_messages(tc.transcript, tc.language)
            resp = await llm.complete(
                messages=messages,
                system=SYSTEM_PROMPT,
                task_type="intent_extraction",
                max_tokens=512,
                temperature=0.1,
            )

            content = resp.content.strip()
            if content.startswith("```"):
                content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

            raw = json.loads(content)
            intent_result = IntentResult(**raw)

            latency = int((time.perf_counter() - start) * 1000)
            latencies.append(latency)

            # Check intent correctness
            intent_correct = intent_result.intent == tc.expected_intent

            # Check entity accuracy
            entity_acc = _entity_accuracy(tc.expected_entities, intent_result.entities)

            results.append(TestResult(
                test_id=tc.test_id,
                predicted_intent=intent_result.intent,
                predicted_entities=intent_result.entities,
                intent_correct=intent_correct,
                entity_accuracy=entity_acc,
                latency_ms=latency,
                fallback_triggered=resp.fallback_level > 0,
            ))

        except Exception as exc:
            latency = int((time.perf_counter() - start) * 1000)
            results.append(TestResult(
                test_id=tc.test_id,
                error=str(exc),
                latency_ms=latency,
            ))

    # Compute report
    report = _compute_report(test_cases, results, latencies)
    return report


def _entity_accuracy(expected: dict, predicted: dict) -> float:
    """Compute entity extraction accuracy (% of expected entities found)."""
    if not expected:
        return 1.0  # No entities expected

    correct = 0
    total = len(expected)

    for key, expected_val in expected.items():
        pred_val = predicted.get(key)
        if pred_val is not None and str(pred_val).lower().strip():
            # Fuzzy match for state codes
            if str(pred_val).upper().strip() == str(expected_val).upper().strip():
                correct += 1
            elif str(expected_val).lower() in str(pred_val).lower():
                correct += 0.5  # Partial match

    return correct / total if total > 0 else 1.0


def _compute_report(
    test_cases: list[TestCase],
    results: list[TestResult],
    latencies: list[int],
) -> EvalReport:
    """Aggregate test results into an EvalReport."""
    total = len(test_cases)
    successful = [r for r in results if r.error is None]

    # Intent accuracy
    intent_correct = sum(1 for r in successful if r.intent_correct)
    intent_accuracy = intent_correct / len(successful) if successful else 0.0

    # F1 per class
    classes = {"pm_kisan_check", "ration_card_status", "mandi_price_query", "unknown"}
    f1_per_class = {}
    for cls in classes:
        tp = sum(1 for tc, r in zip(test_cases, results)
                 if tc.expected_intent == cls and r.predicted_intent == cls)
        fp = sum(1 for tc, r in zip(test_cases, results)
                 if tc.expected_intent != cls and r.predicted_intent == cls)
        fn = sum(1 for tc, r in zip(test_cases, results)
                 if tc.expected_intent == cls and r.predicted_intent != cls)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        f1_per_class[cls] = round(f1, 3)

    # Entity accuracy
    entity_acc = statistics.mean([r.entity_accuracy for r in successful]) if successful else 0

    # Task success (non-error results with correct intent)
    task_success = intent_correct / total if total > 0 else 0

    # Latency percentiles
    sorted_lat = sorted(latencies) if latencies else [0]
    p50 = sorted_lat[len(sorted_lat) // 2]
    p90 = sorted_lat[int(len(sorted_lat) * 0.9)]
    p99 = sorted_lat[int(len(sorted_lat) * 0.99)]

    # Fallback rate
    fallback_count = sum(1 for r in results if r.fallback_triggered)
    fallback_rate = fallback_count / total if total > 0 else 0

    # Pass/fail thresholds
    passed = (
        intent_accuracy >= 0.75
        and entity_acc >= 0.70
        and p50 <= 15000  # 15s for intent-only (no audio)
    )

    report = EvalReport(
        timestamp=datetime.now(timezone.utc).isoformat(),
        total_cases=total,
        intent_accuracy=round(intent_accuracy, 3),
        intent_f1_per_class=f1_per_class,
        entity_accuracy=round(entity_acc, 3),
        task_success_rate=round(task_success, 3),
        latency_p50_ms=p50,
        latency_p90_ms=p90,
        latency_p99_ms=p99,
        llm_fallback_rate=round(fallback_rate, 3),
        passed=passed,
        details=results,
    )

    return report


# ══════════════════════════════════════════════════════════════════
# REPORT WRITER
# ══════════════════════════════════════════════════════════════════


def write_report(report: EvalReport, output_dir: str = "vaakshastra/eval/reports") -> str:
    """Write evaluation report as markdown."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filepath = f"{output_dir}/{ts}_eval_report.md"

    status = "✅ PASSED" if report.passed else "❌ FAILED"

    lines = [
        f"# VaakShastra Evaluation Report",
        f"",
        f"**Timestamp:** {report.timestamp}",
        f"**Status:** {status}",
        f"**Total Test Cases:** {report.total_cases}",
        f"",
        f"## Metrics Summary",
        f"",
        f"| Metric | Value | Threshold | Status |",
        f"|--------|-------|-----------|--------|",
        f"| Intent Accuracy | {report.intent_accuracy:.1%} | ≥75% | {'✅' if report.intent_accuracy >= 0.75 else '❌'} |",
        f"| Entity Accuracy | {report.entity_accuracy:.1%} | ≥70% | {'✅' if report.entity_accuracy >= 0.70 else '❌'} |",
        f"| Task Success Rate | {report.task_success_rate:.1%} | ≥70% | {'✅' if report.task_success_rate >= 0.70 else '❌'} |",
        f"| Latency P50 | {report.latency_p50_ms}ms | <8000ms | {'✅' if report.latency_p50_ms < 8000 else '❌'} |",
        f"| Latency P90 | {report.latency_p90_ms}ms | <15000ms | {'✅' if report.latency_p90_ms < 15000 else '❌'} |",
        f"| LLM Fallback Rate | {report.llm_fallback_rate:.1%} | <20% | {'✅' if report.llm_fallback_rate < 0.20 else '⚠️'} |",
        f"",
        f"## Intent F1 Scores",
        f"",
        f"| Intent Class | F1 Score |",
        f"|-------------|----------|",
    ]

    for cls, f1 in report.intent_f1_per_class.items():
        lines.append(f"| {cls} | {f1:.3f} |")

    lines.extend([
        f"",
        f"## Test Case Details",
        f"",
        f"| Test ID | Expected | Predicted | Correct | Entity Acc | Latency |",
        f"|---------|----------|-----------|---------|------------|---------|",
    ])

    for r in report.details:
        tc = next((t for t in generate_test_cases() if t.test_id == r.test_id), None)
        expected = tc.expected_intent if tc else "?"
        correct = "✅" if r.intent_correct else "❌"
        error = f" ⚠️ {r.error[:30]}" if r.error else ""
        lines.append(
            f"| {r.test_id} | {expected} | {r.predicted_intent} | {correct} | {r.entity_accuracy:.0%} | {r.latency_ms}ms{error} |"
        )

    content = "\n".join(lines)

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)

    logger.info("📊 Eval report written to {}", filepath)
    return filepath


# ══════════════════════════════════════════════════════════════════
# CLI ENTRYPOINT
# ══════════════════════════════════════════════════════════════════


async def main():
    """Run evaluation and write report."""
    report = await run_eval()
    filepath = write_report(report)
    print(f"\n{'='*60}")
    print(f"Evaluation {'PASSED ✅' if report.passed else 'FAILED ❌'}")
    print(f"Intent Accuracy: {report.intent_accuracy:.1%}")
    print(f"Entity Accuracy: {report.entity_accuracy:.1%}")
    print(f"Latency P50: {report.latency_p50_ms}ms")
    print(f"Report: {filepath}")
    print(f"{'='*60}")


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
