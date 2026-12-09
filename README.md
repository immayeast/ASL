# ASL Conversation Agent

An agentic interpreter for **isolated American Sign Language signs**. You upload a short video or image (or
record one with the webcam), and the system returns the English word with an honest confidence. When the evidence
is weak it looks again, asks the signer to confirm, or declines.

> ASL Conversation Agent recognizes one sign at a time from a 15-sign vocabulary. It is a course project, not a translator,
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

### First run: install the pretrained sign model

`scripts/setup.sh` also installs a pretrained recognizer for **250 everyday ASL signs**: the temporal transformer
from [asl-realtime](https://github.com/ceydaakin/asl-realtime) (MIT), trained on Google's Isolated Sign Language
Recognition dataset (21 Deaf signers). Its author reports 74.7% top-1 and 92.3% top-5 on signers it never saw.
It reads hand, arm and lip landmarks, is 1.5 MB, and takes a few milliseconds per sign on a CPU, so it runs on
every sign of a live conversation. To install it by hand:

```bash
backend/.venv/bin/python scripts/download_sign_model.py              # via kagglehub
backend/.venv/bin/python scripts/download_sign_model.py --file asl_int8.tflite   # a file from the Kaggle model page
```

When it is installed, live translation and conversation use it first; the classifier you train yourself is the
fallback. Without either, real recognition is limited to the MediaPipe gesture recognizer (I LOVE YOU only).
Other options:

- **Demo mode** to present the agent: set `ASL_DEMO_MODE=true` in `.env`. The Interpret page then offers scripted
  scenarios (clear sign, ambiguous, left-handed, unsupported sign, no hands). Only the recognizer's candidate list
  is scripted; validation, landmark detection, the agent loop and the trace are real. Demo runs are labelled DEMO
  everywhere and are excluded from statistics.
- **Train a classifier** (below).

## Train our own sign model (ASL Citizen)

The published model knows 250 signs from a children's vocabulary app, misses everyday ones like WANT, YOU, NAME
and HELP, and only sees the lips, the dominant hand and its arm. These scripts train a model of our own on
[ASL Citizen](https://www.microsoft.com/en-us/download/details.aspx?id=105253) (2,700 signs recorded on home
webcams by 52 signers). By default (`--arch body`) it reads both hands, the shoulders and head, and the face
points that carry expression (eyebrows, eyes, mouth), all measured from the shoulders, plus each hand's shape.
It trains from scratch; the published model is only its teacher on the signs both know. `--arch published`
instead keeps training the published model and adds signs to it. Run them on your own machine (the dataset is 43 GB):

```bash
backend/.venv/bin/pip install -r scripts/requirements-sign-training.txt
backend/.venv/bin/python scripts/extract_sign_clips.py --asl-citizen ~/datasets/ASL_Citizen --list-glosses   # which signs match
backend/.venv/bin/python scripts/extract_sign_clips.py --asl-citizen ~/datasets/ASL_Citizen     # landmarks, resumable
backend/.venv/bin/python scripts/train_sign_model.py                                             # train, test, install
```

Google's Kaggle [asl-signs](https://www.kaggle.com/competitions/asl-signs/data) data adds 94,000 clips of 250 signs by
21 Deaf signers. It is already landmarks, so it converts in minutes, into its own folder, straight from the
downloaded zip (or the unzipped folder); train on both:

```bash
backend/.venv/bin/python scripts/extract_sign_clips.py --asl-signs ~/Downloads/asl-signs.zip --out data/sign_clips_islr
backend/.venv/bin/python scripts/train_sign_model.py --clips data/sign_clips data/sign_clips_islr
```

Extraction runs the app's own MediaPipe path on 480-pixel frames at 15 per second, on all cores but one, and can
be stopped and rerun. Training prints accuracy on the test split's signers (people it never trained on) next to
the published model's on the same clips, then installs `backend/assets/sign_model/asl_finetuned.onnx`; restart the
backend to use it, and delete that file (and its `.json`) to go back. Your own clips work too: `--csv clips.csv`
with columns `path,label,signer,split`. The sign list is in `scripts/sign_training/clips.py`, or pass `--signs file.txt`.

The body model's input is `body-v3` (`--input`). Like `body-v2` it measures each hand from the nose, eyes, ears,
eyebrows and mouth, reads the eyebrows (raised or pressed down), eyes and mouth as expressions, and adds how fast the
hands and arms move. On top of that it uses more of what MediaPipe reports:

* **Hand depth.** MediaPipe gives every hand point a z (its depth relative to the wrist), which earlier inputs threw
  away. From it come which way the palm faces and the fingers point, how much each finger joint bends, how spread the
  fingers are and how close the thumb is to each fingertip: palm in and palm out, or a bent and a straight finger
  seen end on, look the same in x/y.
* **Hands meeting.** Where the dominant hand is relative to the other palm, for signs like MORE, HELP or SHOE.
* **Camera shape.** MediaPipe's x is a fraction of the frame's width and y of its height, so the same signer is
  measured twice as tall on a portrait phone as on a landscape webcam, and the training sets mix both. The frame's
  shape is estimated from the face (or the shoulders) and undone.
* **Tracking dropouts.** A hand MediaPipe loses for up to 3 frames during fast movement is filled in between the
  frames around it, instead of vanishing mid-sign.

Clips extracted before `body-v3` have no hand depth; `extract_sign_clips.py` redoes them when rerun (minutes for
asl-signs, about as long as the first time for ASL Citizen), and training on them anyway works but learns those clips
from x/y only. `--input body-v2` or `body-v1` trains the older layouts.

**Early recognition.** A quarter of the training clips (`--prefix`) are cut to their first 45-75%, so the model also
learns each sign from its beginning; the report adds its top-1 from the first 60% of each test clip. In a call the
app reads the sign in progress every 250 ms, and when two guesses in a row agree at 85% or more the word shows at once
(with a ✓) and the sign closes on a 150 ms pause instead of 350 ms; the finished sign is still read in full and that
reading is the one the agent gets. A sentence ends 0.5 s after a confident sign (0.8 s otherwise), and as soon as the
hands are lowered: out of the picture, or resting still at its bottom edge.

**Sign locations.** Where a sign is made relative to the face (forehead, eyes, mouth, chin, chest or to the side) is one
of ASL's parameters. After training, every sign's usual location is measured from its training clips on a grid
centred on the nose, in shoulder widths. The recognizer then reweights its probabilities by how well the location of
the sign just made matches each candidate's. How much this counts is picked on the val split, and it stays off (weight
0) when it does not help; the report shows test top-1 with it as "checked against sign locations". The face's other
cue, the eyebrows (raised for a yes/no question, lowered for a wh-question), is measured live and passed to the agent.

### Fingerspelling

Names and words the sign model gets wrong can be fingerspelled. `scripts/train_fingerspelling.py` trains a reader on
Kaggle's [asl-fingerspelling](https://www.kaggle.com/competitions/asl-fingerspelling/data) landmarks (phrases spelled
by 100+ signers): a CTC model that turns a stretch of the signing hand's frames into letters, without pauses between
them. It reads the zip as downloaded, keeping only the hands, nose and shoulders (a few GB in `data/fingerspell`),
and installs `backend/assets/fingerspell/fingerspell.onnx`:

```bash
backend/.venv/bin/python scripts/train_fingerspelling.py --data ~/Downloads/asl-fingerspelling.zip --hours 4
```

### Train overnight

`scripts/train_overnight.sh` does all of it unattended: it converts asl-signs (and, with `ASL_CITIZEN=<folder>`,
re-extracts ASL Citizen clips that lack hand depth), trains the sign model on every clip
folder and your corrections, exports the agent's sign animations and trains the fingerspelling reader, installing
each model only if it beats the installed one (the replaced one goes to `previous/`). It waits for downloads still
in progress and logs to `runs/overnight-<date>.log`. On a Mac, keep it awake with:

```bash
caffeinate -i scripts/train_overnight.sh    # ASL_SIGNS=... ASL_FINGERSPELLING=... if the zips are not in ~/Downloads
                                            # ASL_CITIZEN=~/datasets/ASL_Citizen to refresh data/sign_clips too
```

Signs you correct during a conversation (see below) are saved in `backend/data/personal/` and the trainer adds them
to its training clips, drawn three times as often (`--personal-weight`), so retraining fits the model to your
signing. A word you typed in becomes a new sign once it has four such clips. `--personal none` leaves them out.

## Train the recognizer

On the **Teach** page, record at least 4 clips for each of at least 2 signs (more signs, more clips and several
people give much better results), then press **Train classifier**. Only landmark features are stored, with consent.

From the command line:

```bash
backend/.venv/bin/python scripts/train_recognizer.py --from-db
```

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

## Talk with the agent (signed conversation)

The **Talk** page (the start page) is a video call with the agent. You sign, pause, and ASL Conversation Agent answers: as a
caption and spoken aloud (**Words**), or played back as signs in its own video tile (**ASL**). It uses the same
camera stream, segmentation and recognizer (the pretrained 250-sign model when installed) as live translation (`WS /api/conversation`), but each utterance goes to a
conversation agent instead of the sentence composer.

- **It keeps the conversation.** Each turn sees the recent exchange and facts it chose to remember about you (for
  example your name), so it can answer follow-ups.
- **It answers in one call.** With an LLM configured (Anthropic or OpenRouter), the agent answers with a single
  `reply` call that also carries any facts to remember (`lookup_signs` is offered only for vocabularies too large to
  list). The chat panel shows how long each answer took. For quicker answers, give the conversation a faster
  model than the planner: `ASL_CONVERSATION_ANTHROPIC_MODEL=claude-haiku-5-5` (or
  `ASL_CONVERSATION_OPENROUTER_MODEL=anthropic/claude-haiku-5.5`).
  Every call is validated (it cannot change a sign the recognizer accepted, and can only pick the
  recognizer's own candidates); a rejected call is fed back so it can correct itself. The chat panel shows what it did.
- **It infers unclear signs from context.** For each sign it gets the recognizer's top five guesses with
  probabilities, including low-confidence ones, and picks the one that makes sense in the conversation.
- **It answers instead of asking.** For an uncertain sign the agent goes with its best reading and answers, without
  repeating it back or asking what you meant. Your caption shows what it understood, with guessed words underlined;
  tap any word to see the recognizer's other readings, pick the right one, spell it, type what it was, or remove it.
  When the signs could mean clearly different things, up to two other readings of the whole utterance appear under
  your caption: tap one and the agent answers that instead. Under its answer are a few quick replies you can tap
  instead of signing. If nothing in an utterance was readable, a short hint says so (without calling the LLM), and
  after two in a row it suggests typing.
- **It reads your eyebrows.** Raised eyebrows mark a yes/no question and lowered, drawn-together eyebrows a
  who/what/where/why/how question, often with no question sign. Each utterance's eyebrows are compared with your
  usual ones during the call, and the agent reads a marked utterance as that kind of question (your caption shows
  "brows up" or "brows down").
- **Fingerspelling.** The **ABC** button reads fingerspelled letters (a name, or a word the model does not know)
  with the fingerspelling reader, showing the letters as it reads them; **Done** sends them as your message.
  **Spell it** on a word you are fixing replaces that word with the spelled one. It needs the reader trained first
  (see Fingerspelling above).
- **It learns from your fixes.** Each fix counts right away: later signs that look like one it misread before lean
  towards what you meant. With **Learn from my corrections** on (the default), the fixed sign's landmarks (hand,
  body and face points, never video) are also saved to `backend/data/personal/` as a training clip for the next
  training run (see above).
- **A sign starts when your hand comes up.** Raising a hand into view opens a sign at once, so the start of a
  sign is not lost while the hand is still slow, and the call sends 640-pixel frames so hands further away are found.
- **You can type instead** with the keyboard button, for words the recognizer does not know.
- **ASL replies** are an ASL gloss. Vocabulary signs are animated from a reference landmark recording when one
  exists, otherwise shown as the gloss with how it is produced; other words are fingerspelled letter by letter. To
  get animations, export reference recordings from Google's ASL Signs dataset (same download as the training
  importer): `python scripts/export_sign_refs.py --root ~/datasets/asl-signs`. After training our own model, export
  them from your extracted clips instead, which covers every sign the model knows:
  `python scripts/export_sign_refs.py --clips data/sign_clips`. They go to `backend/data/sign_refs/` and stay local.
- **Its vocabulary is the model's.** With the trained model installed, the agent understands and can sign back
  every sign the model knows (366), not only the app's small hand-written vocabulary.

A real conversation needs a language model: set `ANTHROPIC_API_KEY` (or `OPENROUTER_API_KEY`) in `backend/.env`.
Without one the call shows "Offline" and the agent works from a small phrase table, taking the recognizer's top guess
for uncertain signs. Only sign labels, scores and typed text are sent to the LLM.

## Live translation (while you sign)

The **Live** page translates as the person signs instead of after a recording. It looks like a video call: the
camera fills the screen, each recognized sign floats up over the video, and the sentence appears as a subtitle (a
transcript panel keeps the history; Escape ends the call). The browser sends about 10 webcam
frames per second over a WebSocket (`/api/live`). The server tracks the hands with MediaPipe, decides online where
each sign starts and ends (a burst of hand movement, ended by a short pause or hold), recognizes each sign as soon as
it ends, and shows it as a caption. Optionally each accepted sign is spoken aloud. While a sign is still in progress
the page shows a tentative guess. When the signer pauses for about 1.5 seconds (or presses **End sentence**), the
signs are turned into one English sentence: by the LLM when one is configured, otherwise word by word.

- Captions use the same acceptance thresholds as the agent. A sign below the bar is shown as uncertain (`Water?`)
  and is never spoken. A sign that looks unlike any trained sign is shown as `?`.
- The LLM only phrases the sentence. It may pick one of the recognizer's own candidates for an uncertain sign, but
  it cannot change an accepted sign or add a sign; invalid answers fall back to word by word. It receives labels and
  scores only.
- A short pause or hold between signs helps. Without one, a long segment is split in two where the hands slow down
  most, when the two halves read as different signs more confidently than the whole; on WLASL clips joined with no
  pause this reads both signs 36% of the time instead of 23% (`evaluation/wlasl_pairs.py`). Fluent signing is
  still not segmented reliably.
- It still recognizes only the trained vocabulary, one sign at a time. Without a trained classifier only I LOVE YOU
  is recognized; train one on the Teach page first.

In testing on a CPU-only machine each frame took about 40 ms (hands and pose), and a caption appears roughly 0.5 to 1 second after the
sign's movement ends. `evaluation/live_eval.py` streams synthetic signing through the same code path; see
[evaluation/results/live-synthetic.md](evaluation/results/live-synthetic.md) (synthetic, not real-world accuracy).

## Optional LLM planner

Put your key in `.env` (never in chat or commits). For OpenRouter:

```bash
ASL_LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=...                       # from https://openrouter.ai/keys
ASL_OPENROUTER_MODEL=openai/gpt-6-luna   # any model with tool calling
```

To use the NYU workshop's model allowance, set `ASL_LLM_PROVIDER=workshop` and put your development token in
`WORKSHOP_TOKEN=` in `.env` (only there). The app uses the model the workshop selects for your run (read from its
bootstrap), and gives every model call its own operation ID so a call that times out is looked up rather than paid for
twice. `scripts/check_agent.py` shows the run, its expiry, usage and selected model before a small test call.

Or Anthropic directly with `ASL_LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY`. With `auto` (the default) the app
uses whichever key is present (workshop token first), else the rule planner. The active planner and what data it receives are shown on the About page. If the LLM fails or picks a non-permitted action, the harness falls back to the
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
- Live translation processes frames in memory and never stores them. Only labels and scores reach the LLM.
- In a conversation, a sign you correct is saved as landmark points (not video) in `backend/data/personal/` while
  "Learn from my corrections" is on. Delete that folder to forget them.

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
| `WS /api/conversation` | signed conversation: everything `/api/live` accepts, plus `{"type": "text", "text"}`, `{"type": "choose", "label"}` and `{"type": "settings", "reply_mode": "asl" \| "words"}`; receives the live messages (without `sentence`) plus `agent_thinking`, `agent_reply` and `settings` |
| `GET /api/signs`, `GET /api/signs/plan?gloss=`, `GET /api/signs/{label}/reference` | signable vocabulary, gloss to sign plan, reference landmark recording |
| `WS /api/live` | live translation: send frames (8-byte little-endian float64 time in ms + JPEG) or `{"type": "landmarks"}`, `{"type": "flush"}`, `{"type": "stop"}`; receive `ready`, `tracking`, `sign_started`, `partial`, `sign`, `utterance_end`, `sentence`, `error` |

Errors are `{"error": {"code", "message"}}` with a stable code (for example `type_mismatch`, `video_too_long`).

## Docs

- [Architecture](docs/architecture.md)
- [Agent execution example](docs/agent_execution_example.md)
- [Limitations and future work](docs/limitations.md)
- [Demo script](docs/demo_script.md)
