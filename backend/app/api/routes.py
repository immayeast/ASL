"""HTTP API."""
from __future__ import annotations

import asyncio
import logging
import re
from urllib.parse import urlsplit

from fastapi import APIRouter, Body, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from ..agent.signing import plan_signs
from ..models.schemas import ClarificationIn, CreateSessionIn, FeedbackIn, InterpretIn, SessionOut, SessionSummary, TraceEvent
from ..services.conversation import ConversationSession
from ..services.live import LiveInputError, parse_text_message
from ..vision.landmarks import LandmarkModelMissing
from ..vision.recognizer import load_demo_scenarios

router = APIRouter(prefix="/api")
log = logging.getLogger(__name__)
GREET = "greet"  # queued first on a conversation socket: the agent opens the call


def not_hosted(request: Request) -> None:
    """Endpoints that change what everyone gets (training, deleting all data) are off when the app is hosted for others."""
    if svc(request).settings.hosted:
        raise HTTPException(403, "This is off on the hosted demo.")


def svc(request: Request):
    return request.app.state.service


@router.get("/health")
def health(request: Request):
    s = svc(request)
    return {"status": "ok", "recognizers": {k: v["available"] for k, v in s.recognizer_status().items()},
            "planner": s.planner_info()["planner"], "demo_mode": s.settings.demo_mode}


@router.get("/system")
def system(request: Request):
    s = svc(request)
    st = s.settings
    return {
        "vocabulary": s.vocab["signs"],
        "vocabulary_version": s.vocab["version"],
        "recognizers": s.recognizer_status(),
        "planner": s.planner_info(),
        "demo_mode": st.demo_mode,
        "demo_scenarios": ({k: v["description"] for k, v in load_demo_scenarios()["scenarios"].items()} if st.demo_mode else {}),
        "limits": {"max_upload_mb": st.max_upload_mb, "max_video_seconds": st.max_video_seconds,
                   "agent_max_iterations": st.agent_max_iterations, "agent_max_recognition_runs": st.agent_max_recognition_runs},
        "privacy": {"raw_media_retained_by_default": False, "vision_runs_locally": True},
        "hosted": st.hosted,
    }


@router.post("/sessions", response_model=SessionOut, status_code=201)
def create_session(request: Request, body: CreateSessionIn | None = None):
    body = body or CreateSessionIn()
    return svc(request).create_session(body.retain_media, body.demo_scenario)


@router.get("/sessions", response_model=list[SessionSummary])
def list_sessions(request: Request):
    return svc(request).list_sessions()


@router.delete("/conversation/memory", status_code=204)
def forget_conversations(request: Request):
    not_hosted(request)
    """The agent forgets everything it remembered from earlier calls."""
    svc(request).forget_conversations()


@router.get("/spelling/words")
def spelled_words(request: Request) -> dict:
    """Names and words the signer spells often: fingerspelled readings close to one of them become that word."""
    return {"words": svc(request).spelled_words.list()}


@router.put("/spelling/words")
def set_spelled_words(request: Request, body: dict = Body(...)) -> dict:
    words = body.get("words")
    if not isinstance(words, list):
        raise HTTPException(422, "'words' must be a list of strings.")
    return {"words": svc(request).spelled_words.set([w for w in words if isinstance(w, str)])}


@router.delete("/sessions")
def delete_all_sessions(request: Request):
    not_hosted(request)
    return svc(request).delete_all()


@router.get("/sessions/{sid}", response_model=SessionOut)
def get_session(sid: str, request: Request):
    return svc(request).get(sid)


@router.post("/sessions/{sid}/media", response_model=SessionOut)
async def upload_media(sid: str, request: Request, file: UploadFile = File(...)):
    return await svc(request).attach_media(sid, file)


@router.post("/sessions/{sid}/interpret", response_model=SessionOut, status_code=202)
def interpret(sid: str, request: Request, body: InterpretIn | None = None):
    body = body or InterpretIn()
    return svc(request).start_interpretation(sid, body.mode)


@router.get("/sessions/{sid}/trace", response_model=list[TraceEvent])
def get_trace(sid: str, request: Request, after: int = 0):
    return svc(request).trace(sid, after)


@router.post("/sessions/{sid}/clarification", response_model=SessionOut)
def clarification(sid: str, body: ClarificationIn, request: Request):
    return svc(request).clarify(sid, body)


@router.post("/sessions/{sid}/feedback", response_model=SessionOut)
def feedback(sid: str, body: FeedbackIn, request: Request):
    return svc(request).submit_feedback(sid, body)


@router.delete("/sessions/{sid}", status_code=204)
def delete_session(sid: str, request: Request):
    svc(request).delete_session(sid)
    return JSONResponse(status_code=204, content=None)


@router.get("/evaluation/summary")
def evaluation_summary(request: Request):
    return svc(request).evaluation_summary()


# ---------------------------------------------------------------- training (Teach page)
@router.get("/training/samples")
def training_counts(request: Request):
    return {"counts": svc(request).samples.counts()}


@router.post("/training/samples", status_code=201)
async def add_sample(request: Request, file: UploadFile = File(...), label: str = Form(...), signer: str = Form("signer-1"),
                     consent: bool = Form(False)):
    not_hosted(request)
    return await svc(request).add_training_sample(file, label, signer, consent)


@router.delete("/training/samples")
def delete_samples(request: Request, label: str | None = None):
    not_hosted(request)
    return {"deleted": svc(request).samples.delete(label=label)}


@router.post("/training/train")
def train(request: Request):
    not_hosted(request)
    return svc(request).train()


# ---------------------------------------------------------------- ASL replies
@router.get("/signs")
def signs(request: Request):
    """The vocabulary the agent can sign, and which signs have a reference recording to animate."""
    s = svc(request)
    refs = set(s.sign_library.labels())
    return {"signs": [{"label": v["label"], "english": v["english"], "hint": v.get("hint"), "has_reference": v["label"] in refs}
                      for v in s.vocab["signs"]]}


@router.get("/signs/plan")
def sign_plan(request: Request, gloss: str):
    """Turn a comma-separated gloss into a playable sign plan (labels, or fingerspelling for other words)."""
    s = svc(request)
    return {"signs": plan_signs([g for g in gloss.split(",")][:32], s.vocab, s.sign_library)}


@router.get("/signs/{label}/reference")
def sign_reference(label: str, request: Request):
    ref = svc(request).sign_library.get(label)
    if ref is None:
        return JSONResponse(status_code=404, content={"error": {"code": "not_found", "message": f"No reference recording for {label}."}})
    return ref


# ---------------------------------------------------------------- live translation
def _origin_allowed(ws: WebSocket) -> bool:
    """Browsers do not apply CORS to WebSockets, so check the Origin header here: same host, or a configured origin."""
    origin = ws.headers.get("origin")
    if not origin:
        return True  # not a browser
    allowed = {o.strip().rstrip("/") for o in ws.app.state.service.settings.cors_origins.split(",") if o.strip()}
    regex = ws.app.state.service.settings.cors_origin_regex
    return (origin.rstrip("/") in allowed or urlsplit(origin).netloc == ws.headers.get("host")
            or bool(regex and re.fullmatch(regex, origin.rstrip("/"))))


@router.websocket("/live")
async def live(ws: WebSocket):
    """Live translation stream. Client -> server: binary frames (8-byte little-endian float64 capture time in ms,
    then a JPEG), or JSON {"type": "landmarks" | "flush" | "stop"}. Server -> client: JSON messages
    (ready, tracking, sign_started, partial, sign, sign_discarded, utterance_end, sentence, error)."""
    if not _origin_allowed(ws):
        await ws.close(code=1008, reason="origin not allowed")
        return
    service = ws.app.state.service
    tr = await run_in_threadpool(service.open_live)
    await ws.accept()
    if tr is None:
        await ws.send_json({"type": "error", "code": "busy", "message": "Too many live streams are open. Close another tab and try again."})
        await ws.close(code=1013)
        return
    send_lock = asyncio.Lock()
    pending: set[asyncio.Task] = set()

    async def send(msg: dict) -> None:
        async with send_lock:
            await ws.send_json(msg)

    async def compose(utterance_id, signs) -> None:
        try:
            await send(await run_in_threadpool(tr.compose, utterance_id, signs))
        except Exception:  # the socket may have closed while the LLM was answering
            log.debug("could not deliver sentence %s", utterance_id, exc_info=True)

    try:
        await send(tr.ready_message())
        while True:
            m = await ws.receive()
            if m["type"] == "websocket.disconnect":
                break
            try:
                if m.get("bytes") is not None:
                    out = await run_in_threadpool(tr.on_frame_packet, m["bytes"])
                else:
                    msg = parse_text_message(m.get("text") or "")
                    kind = msg["type"]
                    if kind == "landmarks":
                        out = await run_in_threadpool(tr.on_landmarks, msg)
                    elif kind == "flush":
                        out = await run_in_threadpool(tr.flush)
                    elif kind == "stop":
                        out = await run_in_threadpool(tr.flush)
                        for x in out.messages:
                            await send(x)
                        for u in out.compose:
                            await compose(*u)
                        await ws.close()
                        break
                    else:
                        raise LiveInputError("bad_message", f"Unknown message type '{kind}'.")
            except LiveInputError as e:
                await send({"type": "error", "code": e.code, "message": e.message})
                continue
            except LandmarkModelMissing as e:
                await send({"type": "error", "code": "mediapipe_missing", "message": str(e), "fatal": True})
                await ws.close(code=1011)
                break
            for x in out.messages:
                await send(x)
            for u in out.compose:
                t = asyncio.create_task(compose(*u))
                pending.add(t)
                t.add_done_callback(pending.discard)
    except WebSocketDisconnect:
        pass
    finally:
        if pending:
            await asyncio.wait(pending, timeout=service.settings.llm_timeout_s + 5)
        await run_in_threadpool(service.close_live, tr)


# ---------------------------------------------------------------- conversation
@router.websocket("/conversation")
async def conversation(ws: WebSocket):
    """A signed conversation with the agent. Accepts everything /api/live accepts, plus JSON
    {"type": "text", "text"} (typed instead of signed), {"type": "choose", "label": str | null} (answer to the
    agent's clarification question), {"type": "correct", "utterance_id", "segment_id", "label" | "text"} (fix a
    word of what was understood), {"type": "reading", "utterance_id", "index"} (pick another reading the agent
    offered), {"type": "spell", "on": bool, "utterance_id"?, "segment_id"?} (fingerspell a name, or the word
    of that sign) and {"type": "settings", "reply_mode": "asl" | "words", "learn": bool}. Sends
    everything /api/live sends except "sentence", plus agent_thinking, agent_reply, learned, spelling and settings."""
    if not _origin_allowed(ws):
        await ws.close(code=1008, reason="origin not allowed")
        return
    service = ws.app.state.service
    conv: ConversationSession | None = await run_in_threadpool(service.open_conversation)
    await ws.accept()
    if conv is None:
        await ws.send_json({"type": "error", "code": "busy", "message": "Too many live streams are open. Close another tab and try again."})
        await ws.close(code=1013)
        return
    send_lock = asyncio.Lock()
    turns: asyncio.Queue = asyncio.Queue()

    async def send(msg: dict) -> None:
        async with send_lock:
            await ws.send_json(msg)

    async def agent_worker() -> None:
        """Answers utterances one at a time, in order, so each turn sees the memory of the ones before it."""
        while True:
            inp = await turns.get()
            if inp is None:
                turns.task_done()
                return
            try:
                if inp == GREET:
                    reply = await run_in_threadpool(conv.greeting)
                else:
                    reply = await run_in_threadpool(conv.respond, inp)
            except Exception as e:  # a bug must not leave the page waiting on "thinking" forever: say so instead
                log.exception("the agent failed to answer utterance %s", getattr(inp, "utterance_id", None))
                reply = {"type": "agent_reply", "utterance_id": getattr(inp, "utterance_id", 0), "kind": "missed",
                         "text": "Something went wrong while answering that. Please sign it again.", "gloss": [], "signs": [],
                         "agent": "error", "words": [], "steps": [], "fallback_reason": f"{type(e).__name__}: {e}"[:200]}
            try:
                await send(reply)
            except Exception:  # the socket may have closed while the agent was answering
                log.debug("could not deliver agent reply %s", getattr(inp, "utterance_id", None), exc_info=True)
            finally:
                turns.task_done()

    async def enqueue(inputs) -> None:
        for inp in inputs:
            await send({"type": "agent_thinking", "utterance_id": inp.utterance_id, "input": inp.kind})
            turns.put_nowait(inp)

    worker = asyncio.create_task(agent_worker())
    try:
        await send(conv.ready_message())
        # the agent opens the call; with a language model that takes a moment, so it runs like any other turn
        await send({"type": "agent_thinking", "utterance_id": 0, "input": "opening"})
        turns.put_nowait(GREET)
        while True:
            m = await ws.receive()
            if m["type"] == "websocket.disconnect":
                break
            out, kind = None, None
            try:
                if m.get("bytes") is not None:
                    out = await run_in_threadpool(conv.tr.on_frame_packet, m["bytes"])
                else:
                    msg = parse_text_message(m.get("text") or "")
                    kind = msg["type"]
                    if kind == "landmarks":
                        out = await run_in_threadpool(conv.tr.on_landmarks, msg)
                    elif kind in ("flush", "stop"):
                        out = await run_in_threadpool(conv.tr.flush)
                    elif kind == "text":
                        await enqueue([conv.text_input(msg)])
                    elif kind == "choose":
                        await enqueue([await run_in_threadpool(conv.choice_input, msg)])
                    elif kind == "correct":
                        inp, ack = await run_in_threadpool(conv.correction, msg)
                        await send(ack)
                        if inp is not None:
                            await enqueue([inp])
                    elif kind == "reading":
                        inp, acks = await run_in_threadpool(conv.reading, msg)
                        for ack in acks:
                            await send(ack)
                        await enqueue([inp])
                    elif kind == "spell":
                        if msg.get("on"):  # a sign in progress ends where the spelling starts
                            out = await run_in_threadpool(conv.tr.flush)
                        msgs, inp = await run_in_threadpool(conv.spell, msg)
                        for x in msgs:
                            await send(x)
                        if inp is not None:
                            await enqueue([inp])
                    elif kind == "settings":
                        await send(conv.set_reply_mode(msg))
                    else:
                        raise LiveInputError("bad_message", f"Unknown message type '{kind}'.")
                    if kind == "stop":
                        for x in out.messages:
                            await send(x)
                        await enqueue(conv.utterances(out))
                        turns.put_nowait(None)
                        await asyncio.wait_for(asyncio.shield(worker), timeout=service.settings.llm_timeout_s * 2 + 5)
                        await ws.close()
                        break
            except LiveInputError as e:
                await send({"type": "error", "code": e.code, "message": e.message})
                continue
            except LandmarkModelMissing as e:
                await send({"type": "error", "code": "mediapipe_missing", "message": str(e), "fatal": True})
                await ws.close(code=1011)
                break
            if out is not None:
                for x in out.messages:
                    await send(x)
                await enqueue(conv.utterances(out))
                if conv.tr.spelling is not None and (preview := await run_in_threadpool(conv.spelling_preview)):
                    await send(preview)
                if conv.spelling_ended():  # hands lowered: read the word now, no "Done" tap needed
                    msgs, inp = await run_in_threadpool(conv.spell, {"type": "spell", "on": False})
                    for x in msgs:
                        await send(x)
                    if inp is not None:
                        await enqueue([inp])
    except (WebSocketDisconnect, asyncio.TimeoutError):
        pass
    finally:
        if not worker.done():
            turns.put_nowait(None)
            try:
                await asyncio.wait_for(worker, timeout=service.settings.llm_timeout_s * 2 + 5)
            except asyncio.TimeoutError:
                worker.cancel()
        await run_in_threadpool(service.close_live, conv)
