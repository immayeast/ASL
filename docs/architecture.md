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
    LP -. text summary only .-> LLM[(Anthropic or OpenRouter)]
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

## Memory

- Session memory: each session's state, attempts and full trace in SQLite.
- Feedback memory: verdicts and corrections from the result screen, summarized on the Evaluation page.
- Training samples: landmark features (never video) recorded with consent on the Teach page.
- Evaluation memory: each `agent_eval.py` run stores its summary, shown on the Evaluation page.

## Code map

| Path | Contents |
|---|---|
| `backend/app/vision/` | media validation, MediaPipe wrapper, quality and segmentation, features, recognizers, training |
| `backend/app/agent/` | state, policy, tools, planners, controller |
| `backend/app/harness/` | tool registry, executor, tracer, stores |
| `backend/app/llm/` | Anthropic and OpenRouter providers |
| `backend/app/services/` | session orchestration, media handling |
| `backend/app/api/routes.py` | HTTP endpoints |
| `frontend/src/` | pages, components, hooks, API client |
| `evaluation/` | synthetic benchmark, baseline vs agent evaluation, demo fixtures |
| `scripts/` | model download, dataset preparation, training, setup and dev scripts |
