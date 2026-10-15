"""Metrics for baseline-vs-agent comparison."""
from __future__ import annotations

from collections import defaultdict
from statistics import mean
from typing import Any

HIGH_CONF = 0.70
OOV = "UNSUPPORTED"


def _r(k: float, n: int) -> float | None:
    return round(k / n, 4) if n else None


def _m(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(mean(xs), 3) if xs else None


def system_metrics(records: list[dict]) -> dict[str, Any]:
    """Each record: truth, outcome_type, label, score, initial_candidates (list of labels), tool_calls,
    recognition_runs, latency_ms, llm_tokens, clarification_options, post_clarification_label, injected_fault, recovered."""
    n = len(records)
    in_vocab = [r for r in records if r["truth"] != OOV]
    top1 = sum(1 for r in in_vocab if r["initial_candidates"][:1] == [r["truth"]])
    top3 = sum(1 for r in in_vocab if r["truth"] in r["initial_candidates"][:3])
    accepted = [r for r in records if r["outcome_type"] == "accepted"]
    acc_correct = [r for r in accepted if r["label"] == r["truth"]]
    wrong = [r for r in accepted if r["label"] != r["truth"]]
    wrong_hi = [r for r in wrong if (r["score"] or 0) >= HIGH_CONF]
    clar = [r for r in records if r["outcome_type"] == "clarification"]
    abst = [r for r in records if r["outcome_type"] == "abstained"]
    should_decline = [r for r in records if r["truth"] == OOV or r["case"] == "missing_hands"]
    declined_ok = [r for r in should_decline if r["outcome_type"] != "accepted"]
    # After simulated signer clarification: signer picks the truth if offered, otherwise "none of these".
    final_correct = sum(1 for r in records if (r["outcome_type"] == "accepted" and r["label"] == r["truth"])
                        or (r["outcome_type"] == "clarification" and r["truth"] in (r["clarification_options"] or [])))
    faults = [r for r in records if r.get("injected_fault")]
    return {
        "n": n,
        "top1_accuracy": _r(top1, len(in_vocab)),
        "top3_accuracy": _r(top3, len(in_vocab)),
        "coverage_accepted": _r(len(accepted), n),
        "accuracy_on_accepted": _r(len(acc_correct), len(accepted)),
        "incorrect_accept_rate": _r(len(wrong), n),
        "incorrect_high_confidence_rate": _r(len(wrong_hi), n),
        "clarification_rate": _r(len(clar), n),
        "abstention_rate": _r(len(abst), n),
        "correct_decline_rate_on_unsupported_or_no_hands": _r(len(declined_ok), len(should_decline)),
        "correct_after_simulated_clarification": _r(final_correct, n),
        "avg_tool_calls": _m([r["tool_calls"] for r in records]),
        "avg_recognition_runs": _m([r["recognition_runs"] for r in records]),
        "avg_latency_ms": _m([r["latency_ms"] for r in records]),
        "avg_llm_tokens": _m([r.get("llm_tokens") for r in records]),
        "fault_cases": len(faults),
        "fault_recovery_rate": _r(sum(1 for r in faults if r.get("recovered")), len(faults)),
    }


def by_case(records: list[dict]) -> dict[str, dict]:
    groups: dict[str, list] = defaultdict(list)
    for r in records:
        groups[r["case"]].append(r)
    return {k: system_metrics(v) for k, v in sorted(groups.items())}


def paired(baseline: list[dict], agent: list[dict]) -> dict[str, Any]:
    """Case-by-case comparison on identical inputs."""
    improved = regressed = unnecessary = same = 0
    for b, a in zip(baseline, agent):
        assert b["clip_id"] == a["clip_id"]
        b_ok = b["outcome_type"] == "accepted" and b["label"] == b["truth"]
        a_ok = a["outcome_type"] == "accepted" and a["label"] == a["truth"]
        b_bad = b["outcome_type"] == "accepted" and b["label"] != b["truth"]
        a_bad = a["outcome_type"] == "accepted" and a["label"] != a["truth"]
        if b_bad and not a_bad:
            improved += 1  # agent avoided or fixed a wrong answer
        elif b_ok and not a_ok:
            regressed += 1  # agent lost a correct answer (abstained, asked, or changed it)
        else:
            same += 1
        if b_ok and a_ok and a["agent_decisions"] > 1:
            unnecessary += 1  # baseline was already right; agent spent extra decisions
    n = len(agent)
    return {"n": n, "agent_improved": improved, "agent_regressed": regressed, "no_change": same,
            "correct_but_extra_decisions": unnecessary, "improved_rate": _r(improved, n), "regressed_rate": _r(regressed, n)}
