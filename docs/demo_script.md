# Demo script (about 6 minutes)

Setup before the demo: `ASL_DEMO_MODE=true` in `.env`, start with `scripts/dev.sh`, open http://127.0.0.1:5173.
Have a short clip with visible hands ready (`frontend/e2e/fixtures/hands.mp4` works). If you trained a classifier
on the Teach page, also prepare one real recording.

Demo scenarios replace only the recognizer's candidate list with scripted values. Validation, quality checks,
landmark detection, the agent loop, the policy and the trace are all real. The UI marks these runs as DEMO.

## 1. The problem (30 s)

Open **About & limitations**. Say: this recognizes one isolated sign from 15, it is not a translator, and a wrong
answer is worse than "I am not sure". The agent's job is to know when to look again, ask, or decline.

## 2. Clear sign (1 min)

Interpret: upload the clip, scenario **clear sign**, System **Agent**.
- Point at the Agent activity panel: quality check with real hand detection, one recognition, the policy accepts,
  finalize. Two decisions, no wasted work.
- Click **Play audio**, then **Correct** to record feedback.

## 3. Left-handed signer (1 min)

Scenario **left handed**. The first recognition is weak and looks unlike the training data. The agent decides to
try a mirrored run, gets a strong result, reproduces it, compares the attempts, then accepts. Read the "Why" lines.

Switch System to **Baseline** with the same scenario: it outputs the weak first guess as if it were the answer.

## 4. Ambiguous sign (1 min)

Scenario **ambiguous**. More evidence keeps two candidates close, so the agent asks the signer. Pick
**Thank you**: the result is marked "Confirmed by signer".

## 5. Unsupported sign and no hands (1 min)

Scenario **unsupported sign**: low scores and high novelty, so the agent abstains and shows the closest guess as
"do not rely on it". Scenario **no hands**: abstains with a re-recording suggestion.

## 6. Evidence (1 min)

Open **Evaluation**: the stored synthetic benchmark comparing baseline and agent (fewer wrong answers, lower
coverage, more tool calls). Stress that it is synthetic. Open **History** to show saved sessions and the delete
buttons. Mention privacy: raw video is deleted after processing unless the user opts in, and no media ever goes to
the LLM.

## 7. Optional: real recognition (1 min)

On **Teach**, show the per-sign sample counts, press **Train classifier** and open the held-out training report,
then interpret a real recording with scenario **None**.
