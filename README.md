# ASL Bridge

An agentic interpreter for **isolated American Sign Language signs**. You upload a short video or image (or
record one with the webcam), and the system returns the English word with an honest confidence. When the evidence
is weak it looks again, asks the signer to confirm, or declines.

> ASL Bridge recognizes one sign at a time from a 15-sign vocabulary. It is a course project, not a translator,
> and must not be used where a wrong word matters. See [docs/limitations.md](docs/limitations.md).

Vocabulary: HELLO, THANK YOU, PLEASE, SORRY, YES, NO, HELP, MORE, WATER, EAT, BATHROOM, NAME, GOOD, FRIEND,
I LOVE YOU (`backend/app/vision/vocabulary.json`).

## How it works

1. The backend validates the upload (real format from magic bytes, size, length) and decodes it.
2. MediaPipe extracts hand and pose landmarks locally. A quality check reports lighting, blur, motion and hand
   visibility.
3. A landmark classifier (logistic regression with temperature-calibrated probabilities) proposes candidate signs.
4. A bounded agent loop (at most 5 decisions and 4 recognition runs) decides what to do next: inspect more frames,
   find the signing segment, try a mirrored run for left-hand-dominant signers, reproduce and compare results,
   ask a clarification question, accept, or abstain. Every step is traced and shown in the UI.
5. The result is shown as text, can be read aloud, and can be rated. Raw media is deleted after processing unless
   the user opts in.

The planner is a local rule policy by default. Optionally an LLM (Anthropic directly, or any tool-calling model via
OpenRouter) chooses among the actions the harness permits. It receives only a short text summary of the evidence,
never video, images or landmarks, and it cannot override the acceptance policy.

Details: [docs/architecture.md](docs/architecture.md) (with diagram) and a real trace in
[docs/agent_execution_example.md](docs/agent_execution_example.md).

## Requirements

- Python 3.11 or 3.12, Node 20+ (tested with Python 3.12 and Node 22)
- Linux only: `sudo apt-get install -y libegl1 libgles2` (MediaPipe needs them even on CPU)
- A webcam is optional

## Setup

```bash
scripts/setup.sh          # venv in backend/.venv, Python and npm deps, MediaPipe models, .env from .env.example
```

Or step by step:

```bash
python3.12 -m venv backend/.venv
backend/.venv/bin/pip install -r backend/requirements-dev.txt
backend/.venv/bin/python scripts/download_models.py     # about 21 MB into backend/assets/mediapipe
(cd frontend && npm ci)
cp .env.example .env
```

## Run

```bash
scripts/dev.sh            # API on http://127.0.0.1:8000, web app on http://127.0.0.1:5173
```

Or in two terminals:

```bash
cd backend && .venv/bin/python -m uvicorn app.main:app --port 8000
cd frontend && npm run dev
```

With Docker: `docker compose up --build`, then open http://localhost:8080. Data persists in the `asl-data` volume.

### First run: no classifier yet

No pretrained ASL weights are included. Until you train one, real recognition is limited to the MediaPipe
gesture recognizer (I LOVE YOU only). You have two options:

- **Demo mode** to present the agent: set `ASL_DEMO_MODE=true` in `.env`. The Interpret page then offers scripted
  scenarios (clear sign, ambiguous, left-handed, unsupported sign, no hands). Only the recognizer's candidate list
  is scripted; validation, landmark detection, the agent loop and the trace are real. Demo runs are labelled DEMO
  everywhere and are excluded from statistics.
- **Train a classifier** (below).

## Train the recognizer

On the **Teach** page, record at least 4 clips for each of at least 2 signs (more signs, more clips and several
people give much better results), then press **Train classifier**. Only landmark features are stored, with consent.

From the command line:

```bash
backend/.venv/bin/python scripts/train_recognizer.py --from-db
```

### Fastest path: Google's ASL Signs dataset

Google's [ASL Signs](https://www.kaggle.com/competitions/asl-signs) dataset (about 94k clips of 250 signs by 21 Deaf
signers) ships as MediaPipe landmarks, so no video decoding is needed. 57 of its signs are in the vocabulary
(`--list-signs` shows the mapping): HELLO, THANK YOU, PLEASE, YES, NO, WATER, EAT, WHERE, WHO, WHY, SICK, HUNGRY, MOM, DAD and more. On kaggle.com,
join the competition to accept its rules, create an API token (Settings, API, Create New Token, saved to
`~/.kaggle/kaggle.json`), then:

```bash
backend/.venv/bin/pip install -r backend/requirements-train.txt
backend/.venv/bin/kaggle competitions download -c asl-signs -p ~/datasets/asl-signs   # tens of GB
unzip -q ~/datasets/asl-signs/asl-signs.zip -d ~/datasets/asl-signs
backend/.venv/bin/python scripts/import_asl_signs.py --root ~/datasets/asl-signs --out data/features/asl-signs.npz
backend/.venv/bin/python scripts/train_recognizer.py --npz data/features/asl-signs.npz
# add your own Teach-page clips for signs the dataset lacks (SORRY, HELP, MORE, NAME, FRIEND, ...):
backend/.venv/bin/python scripts/train_recognizer.py --npz data/features/asl-signs.npz --from-db
```

The importer runs each clip through the same segment detection and feature code as live recognition. The report
printed at the end gives top-1 and top-3 accuracy on signers the model never saw during training.

### Other datasets

With a dataset (for example [ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/), which you
download yourself and use under its license):

```bash
backend/.venv/bin/python scripts/prepare_dataset.py --asl-citizen /path/to/ASL_Citizen --split train --out data/features/aslc-train.npz
backend/.venv/bin/python scripts/train_recognizer.py --npz data/features/aslc-train.npz
# or any CSV of clips with columns path,label,signer:
backend/.venv/bin/python scripts/prepare_dataset.py --csv clips.csv --out data/features/mine.npz
```

The training report uses a signer-independent held-out split whenever two or more signers are present. The model is
written to `backend/data/models/sign_classifier.joblib` and picked up without a restart.

## Optional LLM planner

Put your key in `.env` (never in chat or commits). For OpenRouter:

```bash
ASL_LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=...                       # from https://openrouter.ai/keys
ASL_OPENROUTER_MODEL=anthropic/claude-opus-5.5   # any model with tool calling
```

Or Anthropic directly with `ASL_LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY`. With `auto` (the default) the app
uses whichever key is present, else the rule planner. The active planner and what data it receives are shown on the About page. If the LLM fails or picks a non-permitted action, the harness falls back to the
rule planner and records why in the trace.

## Tests

```bash
cd backend && .venv/bin/python -m pytest -q        # 64 tests: media validation, features, real MediaPipe on sample
                                                   # images, harness, policy, controller, API, end-to-end smoke
cd backend && .venv/bin/ruff check .
cd frontend && npm run lint && npm run typecheck && npm test   # includes the upload-to-feedback critical flow
cd frontend && npm run e2e     # Playwright: real backend in demo mode + web app in Chromium
```

`npm run e2e` starts both servers itself. It uses `backend/.venv/bin/python` (override with `ASL_PYTHON`) and
Playwright's Chromium (`npx playwright install chromium`, or point `PLAYWRIGHT_CHROMIUM_PATH` at a Chromium binary).

## Evaluation: agent vs single-pass baseline

```bash
backend/.venv/bin/python evaluation/agent_eval.py                 # synthetic benchmark, rule planner
backend/.venv/bin/python evaluation/agent_eval.py --planner llm   # uses the LLM planner from .env
backend/.venv/bin/python evaluation/agent_eval.py --videos heldout.csv   # real clips: path,label,signer
```

Results go to `evaluation/results/` and to the app database (Evaluation page). The committed run is on a **synthetic
landmark benchmark**: procedural, non-linguistic prototypes, trained on synthetic signers S1 to S6 and tested on
S7 to S9 under perturbations (left-handed, blur, poor lighting, fast motion, occlusion, idle padding, look-alike
blends, unsupported signs, missing hands). It measures the harness, **not** real ASL accuracy.

| Metric (366 test inputs) | Baseline | Agent |
|---|---|---|
| Accuracy on accepted answers | 0.72 | 0.87 |
| Incorrect accepts (share of all inputs) | 0.27 | 0.10 |
| Correctly declined unsupported sign / no hands | 0.45 | 1.00 |
| Coverage (share of inputs accepted) | 0.96 | 0.80 |
| Average tool calls | 2 | 4.4 |
| Recovery after one injected tool failure | | 1.00 (50 runs) |

The agent trades coverage and extra computation for fewer wrong answers. It fixes most left-handed inputs
(accuracy on accepted 0.22 to 0.78) but not blends of two similar signs, where the classifier is confidently
wrong. Full table: [evaluation/results/synthetic-rule.md](evaluation/results/synthetic-rule.md).

## Privacy

- Recognition runs locally. No media is sent to any third party, including the LLM planner.
- Raw uploads are deleted after processing unless the "Keep my recording" box is ticked.
- Kept: landmark-derived summaries, scores, the trace and feedback. History lets you delete a session or everything.
- The camera turns on only when you ask and turns off after recording. The microphone is never used.

## Configuration

All settings are environment variables with the `ASL_` prefix (see [.env.example](.env.example)): data directory,
upload limits, agent budgets, timeouts, demo mode, LLM provider and model, CORS origins.

## API

| Method and path | Purpose |
|---|---|
| `GET /api/health`, `GET /api/system` | status, vocabulary, recognizers, planner, limits |
| `POST /api/sessions` | create a session (`retain_media`, `demo_scenario`) |
| `POST /api/sessions/{id}/media` | upload the image or video (multipart `file`) |
| `POST /api/sessions/{id}/interpret` | start the run (`mode`: `agent` or `baseline`), returns 202 |
| `GET /api/sessions/{id}` | poll state and outcome |
| `GET /api/sessions/{id}/trace?after=N` | trace events after sequence N |
| `POST /api/sessions/{id}/clarification` | answer a clarification (`select`, `none_of_these`, `rerecord`) |
| `POST /api/sessions/{id}/feedback` | rate a result |
| `GET /api/sessions`, `DELETE /api/sessions`, `DELETE /api/sessions/{id}` | history and deletion |
| `GET /api/evaluation/summary` | live and stored evaluation figures |
| `GET/POST/DELETE /api/training/samples`, `POST /api/training/train` | Teach page |

Errors are `{"error": {"code", "message"}}` with a stable code (for example `type_mismatch`, `video_too_long`).

## Docs

- [Architecture](docs/architecture.md)
- [Agent execution example](docs/agent_execution_example.md)
- [Limitations and future work](docs/limitations.md)
- [Demo script](docs/demo_script.md)
