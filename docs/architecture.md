# Architecture

ASL Bridge is a FastAPI backend and a React web app. Recognition runs locally (MediaPipe landmarks and a
scikit-learn classifier). An optional LLM can act as the planner, but it only receives a short text summary
of the evidence, never media.

```mermaid
flowchart LR
  subgraph Browser["Web app (React + Vite)"]
    IN[Input panel<br/>upload / webcam] --> API_C[api client]
    API_C -->|poll session + trace| RES[Interpretation panel]
    API_C --> ACT[Agent activity panel]
    HIST[History] & EVAL[Evaluation] & TEACH[Teach] & ABOUT[About]
  end

  subgraph Backend["FastAPI backend"]
    R[/api routes/] --> SVC[InterpretationService<br/>background thread per run]
    SVC --> MS[media_service<br/>validate, decode, discard]
    SVC --> CTRL[AgentController<br/>bounded state machine]
    CTRL --> PL{Planner}
    PL -->|default| RP[RulePlanner]
    PL -->|optional| LP[LLMPlanner]
    LP -. text summary only .-> LLM[(Anthropic, OpenAI or OpenRouter)]
    CTRL --> EX[ToolExecutor<br/>schema check, timeout, retry]
    EX --> REG[ToolRegistry: 8 typed tools]
    REG --> VIS[Vision: MediaPipe landmarks,<br/>quality, segments, features]
    REG --> REC[Recognizers:<br/>landmark classifier,<br/>MediaPipe gesture, demo fixtures]
    CTRL --> TR[Tracer]
    TR --> DB[(SQLite: sessions, trace,<br/>feedback, samples, evaluations)]
    SVC --> DB
  end

  API_C -->|HTTP JSON + multipart| R
```

## Request lifecycle

1. `POST /api/sessions` creates a session (consent flag `retain_media`, mode `agent` or `baseline`).
2. `POST /api/sessions/{id}/media` streams the upload to disk with a size limit, sniffs the real format from
   magic bytes, checks it against the declared MIME type, and decodes it (video length and frame-count limits).
3. `POST /api/sessions/{id}/interpret` returns 202 and starts the agent in a background thread.
4. The web app polls `GET /api/sessions/{id}` and `GET /api/sessions/{id}/trace?after=<seq>` until the session is
   `completed`, `awaiting_clarification` or `failed`.
5. Raw media is deleted when the run ends unless the user ticked the consent box. Landmark summaries, scores and
   the trace are kept so History and Evaluation work.

## Agent controller

Phases: `RECEIVE_INPUT → VALIDATE_INPUT → EXTRACT_FEATURES → INITIAL_RECOGNITION → AGENT_EVALUATION ⇄
INSPECT_MORE_EVIDENCE / REEVALUATE → PRESENT_RESULT` (or `AWAITING_CLARIFICATION`).

On each iteration the policy (`app/agent/policies.py`) summarizes the evidence and returns:
- a level (`accept`, `gather`, `clarify`, `abstain`),
- the set of actions permitted right now (budget and evidence aware),
- a recommended action with a reason.

The planner picks one permitted action. The rule planner takes the recommendation. The LLM planner gets the
same summary and the permitted tools as function definitions. If it errors or picks something not permitted, the
harness falls back to the rule planner and records why in the trace.

Hard limits: 5 planner decisions, 4 recognition runs, 1 clarification, a per-tool timeout and a whole-request
deadline. When the budget runs out the controller finalizes only if the evidence already meets the acceptance
policy, otherwise it abstains.

## Tools

| Tool | What it does | Idempotent / retried |
|---|---|---|
| `check_input_quality` | lighting, blur, motion, hand visibility on sampled frames | yes |
| `inspect_frames` | runs hand detection on more frames (denser, or with a lower threshold) | yes |
| `inspect_segment` | finds the active signing segment and trims idle frames | yes |
| `run_recognition` | runs a recognizer on a variant (method, mirrored, dense, segment) | yes |
| `compare_candidates` | combines repeated attempts of one variant into a consensus | yes |
| `request_clarification` | asks the signer to choose among the top candidates | no, terminal |
| `finalize_interpretation` | accepts a label, only if the policy allows it | no, terminal |
| `abstain` | declines with a reason code and a suggestion | no, terminal |

Every tool has Pydantic input and output models. The executor validates arguments against the JSON schema,
enforces a timeout, retries idempotent tools on retryable errors, and normalizes failures into
`ToolError(code, message, retryable)` so the agent can recover.

## Uncertainty policy

- Accept when the top probability is at least 0.70 and the margin over the runner-up is at least 0.25
  (0.82 when quality is poor; 0.80 when the score is uncalibrated).
- Novelty (nearest-neighbour distance to training data, scaled by held-out signers) above 1.2 blocks acceptance
  and triggers a mirrored run first, since left-hand-dominant signing is the most common cause.
- After the agent has re-processed the input, acceptance also needs a reproduced result (2 attempts of the same
  variant) combined with `compare_candidates`.
- Close candidates after more evidence lead to a clarification question. Low scores with high novelty, or no
  hands, lead to abstention.
- Scores are shown as probabilities only when the model is temperature-calibrated; otherwise the UI says
  "model score (not a probability)".

## Live translation

`WS /api/live` (`backend/app/api/routes.py`) serves one `LiveTranslator` (`backend/app/services/live.py`) per
connection, limited by `ASL_LIVE_MAX_SESSIONS`.

1. Each binary frame is decoded and passed to MediaPipe hand and pose landmarkers kept open in streaming (VIDEO)
   mode. Clients that track hands themselves can send `landmarks` messages instead. Every frame is answered with a
   `tracking` message, which the page uses for flow control (at most two frames in flight) and to draw the hands.
2. `StreamSegmenter` (`backend/app/vision/streaming.py`) measures hand activity (smoothed wrist travel plus
   handshape change, in palm lengths per second). A sign opens when activity stays high, and closes on a short
   hold, when the hands leave the frame, or at a length cap. A longer pause ends the utterance. A closed segment
   longer than 0.9 s is tried as two signs (cut at its slowest point or at 40/50/60%); it is split when both halves
   read as different signs with at least 1.3 times the whole's confidence (`LiveTranslator._split`). Face landmarks
   during the utterance give its eyebrow marker (`app/vision/face_markers.py`), sent with `utterance_end`.
3. During a sign, the classifier runs on the frames so far every 0.45 s (`partial`). When it closes, the sign's
   frames are put on a uniform 30 fps timeline and recognized like an upload. If the result misses the bar, a
   mirrored pass runs once (left-hand-dominant signers). `judge()` applies the policy thresholds and the caption is
   sent as `sign` with status `accepted`, `uncertain` or `unrecognized`.
4. At the end of an utterance the composer (`backend/app/agent/composer.py`) runs off the event loop. The LLM
   composer gets the accepted signs and the candidates of uncertain ones, calls a `compose_sentence` tool, and is
   validated (accepted labels unchanged, picks only from offered candidates); otherwise the rule composer joins the
   accepted glosses. The result is sent as `sentence`.

## Conversation

`WS /api/conversation` serves one `ConversationSession` (`backend/app/services/conversation.py`): a
`LiveTranslator` for the camera stream plus a `ConversationAgent` (`backend/app/agent/conversation.py`) with its
own memory. It shares the live-stream limit.

1. Frames go through the live pipeline above. At each `utterance_end` the session builds an agent input from the
   accepted and uncertain signs, or, when every sign was unreadable, an empty input that counts the misses. Typed
   messages (`text`) and corrections (`correct`) are inputs too. Before the agent sees a sign, `PersonalLearning`
   (`backend/app/services/learning.py`) re-scores its candidates from this signer's earlier fixes.
2. Inputs are queued and answered one at a time by a worker task, so each turn sees the memory of the ones before.
   The page gets `agent_thinking` at once and `agent_reply` when the turn ends.
3. The agent grades the input (`clear`, `partial`, `unclear`, `typed`, `confirmed`). An unclear input gets a
   `missed` hint, without the LLM, that is not a turn of the conversation. Otherwise the LLM normally answers in one `reply` call
   that also lists facts to remember; `lookup_signs` is offered only when the vocabulary is too large to list in
   the prompt, and a rejected call is retried, up to `ASL_CONVERSATION_MAX_STEPS` calls (the last offers only
   `reply`). `ASL_CONVERSATION_ANTHROPIC_MODEL` / `ASL_CONVERSATION_OPENAI_MODEL` / `ASL_CONVERSATION_OPENROUTER_MODEL` give it its own model. It never asks what a sign was: it answers its best reading, and each word of that reading
   carries the recognizer's alternatives for the page's tap-to-fix. The prompt holds the remembered facts, the
   last 12 turns and the signer's earlier corrections. Each call is validated like the composer's (accepted signs
   unchanged, choices only from the recognizer's candidates); a rejected call becomes an observation for the next
   step. Provider errors or no valid answer fall back to `RuleResponder`, which takes each sign's top candidate.
4. A `correct` message (`utterance_id`, `segment_id`, and a `label` from the alternatives, a typed `text`, or
   neither to remove the word) rebuilds that utterance with the fix as a confirmed sign and runs it as a
   correction turn, so the agent re-answers. The session acknowledges it with `learned`, records the fix in
   `data/personal/adaptation.json`, and, with learning on, saves the sign's Holistic frames (kept per segment by
   the live translator) as a float16 training clip in `data/personal/train/` listed in `train.csv`, the format
   `scripts/extract_sign_clips.py` writes. `scripts/train_sign_model.py` adds those clips to its training data.
5. The `reply` call may also give up to two other `readings` of the utterance (each with its own choices,
   validated the same way; invalid ones are dropped) and up to three `suggestions` (quick replies). A `reading`
   message (`utterance_id`, `index`) turns the picked reading into a correction turn, learning from every sign it
   changes. A `text` message with `how: "picked"` is a tapped suggestion. The utterance's eyebrow marker goes to
   the LLM as `face`, and the prompt reads raised brows as a yes/no question and lowered ones as a wh-question.
6. `spell` (`on: true`, optionally with `utterance_id` and `segment_id`) makes the translator collect Holistic
   frames instead of segmenting signs; every few frames the session sends a `spelling` preview read by
   `FingerspellReader` (`backend/app/vision/fingerspell.py`, a CTC model from `scripts/train_fingerspelling.py`).
   `spell` with `on: false` reads the letters and sends them on as a spelled message, or, with a target, as a typed
   correction of that word; `cancel: true` drops them.
7. The reply's ASL gloss is turned into a sign plan (`backend/app/agent/signing.py`): vocabulary labels become
   signs (animated from `<data_dir>/sign_refs/<LABEL>.json` when present, from `scripts/export_sign_refs.py`),
   everything else is fingerspelled.

## Pretrained sign model

`sign_transformer` (`backend/app/vision/sign_model.py`) runs the asl-realtime transformer (TFLite, via
`ai-edge-litert`) on each live sign. Its input is the sign's frames in MediaPipe Holistic layout: 40 lip points
(from the face landmarker, run only on frames with a hand), the 21 points of the dominant hand and 5 points of
that arm (elbow, wrist and three hand points from the pose). Hands are assigned to the signer's left or right by
the nearest pose wrist, as Holistic does. Frames without the dominant hand are dropped, right-dominant signing is
mirrored, and the clip is fitted into 64 frames; this matches asl-realtime's own live preprocessing exactly
(checked against its `live.to_window`). The output is 250 probabilities; dataset signs are mapped to vocabulary
labels where they exist, and the rest keep their own name. Scores are not recalibrated, so live captions use the
stricter uncalibrated bar (0.80). In conversation mode every sign with candidates, including low-confidence
ones, goes to the agent with its top five guesses.


**Training our own model.** `scripts/extract_sign_clips.py` stores, per video, the Holistic points either model
can read (hands, arms, upper body, lips, eyebrows, eyes), from the app's own landmarkers on 480-pixel frames.
`scripts/train_sign_model.py` then trains one of two models and exports ONNX, which the recognizer runs with
onnxruntime in place of the published TFLite file when `asl_finetuned.onnx` and its `.json` (sign list, input
layout, test report) are installed:

- `body` (default): `body_window()` in `vision/sign_model.py`, shared by training and the live app, measures every
  point from the clip's median shoulder midpoint in shoulder widths (falling back to the face), mirrors
  right-dominant signing with left/right points swapped, and adds each hand relative to its wrist and per-frame
  flags for what was seen (393 features per frame). A fresh transformer learns from the clips, with a distillation
  loss towards the published model on the signs both know.
- `published`: `scripts/sign_training/net.py` rebuilds the published transformer in PyTorch from the TFLite file
  (its export folds each block's LayerNorm into the next linear layer, which an identity-affine LayerNorm plus the
  folded weights reproduces: max probability difference 4e-6), widens the head with new signs and keeps training
  it, distilling from the original on its 250 classes.

Both use speed, crop, frame-drop, rotation/scale/aspect, hand-jitter and face-drop augmentation, and every added
sign counts as core in the recognizer's prior.
## Memory

- Session memory: each session's state, attempts and full trace in SQLite.
- Conversation memory: the turns, remembered facts and open question of one conversation, kept in memory for the
  length of the call only.
- Feedback memory: verdicts and corrections from the result screen, summarized on the Evaluation page.
- Training samples: landmark features (never video) recorded with consent on the Teach page.
- Evaluation memory: each `agent_eval.py` run stores its summary, shown on the Evaluation page.

## Code map

| Path | Contents |
|---|---|
| `backend/app/vision/` | media validation, MediaPipe wrapper, quality and segmentation, live segmentation, features, recognizers, training |
| `backend/app/agent/` | state, policy, tools, planners, controller, live sentence composer, conversation agent, ASL sign plans |
| `backend/app/harness/` | tool registry, executor, tracer, stores |
| `backend/app/llm/` | Anthropic, OpenAI and OpenRouter providers |
| `backend/app/services/` | session orchestration, media handling, live translation, conversation sessions |
| `backend/app/api/routes.py` | HTTP endpoints |
| `frontend/src/` | pages, components, hooks, API client |
| `evaluation/` | synthetic benchmark, baseline vs agent evaluation, demo fixtures |
| `scripts/` | model download, dataset preparation, training, setup and dev scripts |
