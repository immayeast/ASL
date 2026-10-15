"""HTTP API."""
from __future__ import annotations

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse

from ..models.schemas import ClarificationIn, CreateSessionIn, FeedbackIn, InterpretIn, SessionOut, SessionSummary, TraceEvent
from ..vision.recognizer import load_demo_scenarios

router = APIRouter(prefix="/api")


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
    }


@router.post("/sessions", response_model=SessionOut, status_code=201)
def create_session(request: Request, body: CreateSessionIn | None = None):
    body = body or CreateSessionIn()
    return svc(request).create_session(body.retain_media, body.demo_scenario)


@router.get("/sessions", response_model=list[SessionSummary])
def list_sessions(request: Request):
    return svc(request).list_sessions()


@router.delete("/sessions")
def delete_all_sessions(request: Request):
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
    return await svc(request).add_training_sample(file, label, signer, consent)


@router.delete("/training/samples")
def delete_samples(request: Request, label: str | None = None):
    return {"deleted": svc(request).samples.delete(label=label)}


@router.post("/training/train")
def train(request: Request):
    return svc(request).train()
