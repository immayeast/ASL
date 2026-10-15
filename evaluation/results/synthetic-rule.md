# Evaluation: synthetic-landmark-benchmark

**SYNTHETIC BENCHMARK.** Procedurally generated landmark sequences from simplified, non-linguistic prototypes. These numbers test the agent harness under controlled conditions and are NOT evidence of real-world ASL recognition performance.

- Planner: `rule`  
- Model: `synthetic-20261015051914`  
- Test clips: 366 (train signers ['S1', 'S2', 'S3', 'S4', 'S5', 'S6'], test signers ['S7', 'S8', 'S9'] (signer-independent))

| Metric | Baseline (single pass) | Agent |
|---|---|---|
| top1_accuracy | 0.727 | 0.727 |
| top3_accuracy | 0.8764 | 0.8764 |
| coverage_accepted | 0.959 | 0.8033 |
| accuracy_on_accepted | 0.7208 | 0.8707 |
| incorrect_accept_rate | 0.2678 | 0.1038 |
| incorrect_high_confidence_rate | 0.1749 | 0.1038 |
| clarification_rate | 0.0 | 0.041 |
| abstention_rate | 0.041 | 0.1557 |
| correct_decline_rate_on_unsupported_or_no_hands | 0.4545 | 1.0 |
| correct_after_simulated_clarification | 0.6913 | 0.7322 |
| avg_tool_calls | 2 | 4.393 |
| avg_recognition_runs | 1 | 1.773 |
| avg_latency_ms | 5.881 | 12.982 |
| avg_llm_tokens | None | None |

## Paired comparison (same inputs)

- Agent avoided or fixed a wrong baseline answer: **61** / 366
- Agent lost a correct baseline answer (asked, abstained or changed it): **28** / 366
- Both correct but the agent spent extra decisions: **35**

## Tool-failure injection

- Runs with one injected transient tool failure: 50
- Recovered to the same outcome as the fault-free run: 1.0

## Per case (agent / baseline accuracy on accepted, coverage)

| Case | Baseline acc / cov | Agent acc / cov | Agent clarify | Agent abstain |
|---|---|---|---|---|
| ambiguous | 0.0 / 1.0 | 0.0 / 1.0 | 0.0 | 0.0 |
| blurry | 1.0 / 1.0 | 1.0 / 0.6667 | 0.0222 | 0.3111 |
| clear | 1.0 / 1.0 | 1.0 / 1.0 | 0.0 | 0.0 |
| fast_motion | 0.8444 / 1.0 | 0.9286 / 0.9333 | 0.0222 | 0.0444 |
| idle_padding | 0.7111 / 1.0 | 0.8889 / 0.8 | 0.0889 | 0.1111 |
| left_handed | 0.2222 / 1.0 | 0.7838 / 0.8222 | 0.1333 | 0.0444 |
| missing_hands | None / 0.0 | None / 0.0 | 0.0 | 1.0 |
| occlusion | 0.9333 / 1.0 | 0.9333 / 1.0 | 0.0 | 0.0 |
| poor_lighting | 0.9111 / 1.0 | 0.9512 / 0.9111 | 0.0667 | 0.0222 |
| unsupported | 0.0 / 1.0 | None / 0.0 | 0.0 | 1.0 |
