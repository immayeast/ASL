"""Application configuration, loaded from environment variables / .env."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(str(REPO_DIR / ".env"), str(BACKEND_DIR / ".env")),
        env_prefix="ASL_",
        extra="ignore",
    )

    # Storage
    data_dir: Path = BACKEND_DIR / "data"
    assets_dir: Path = BACKEND_DIR / "assets"
    vocabulary_path: Path = BACKEND_DIR / "app" / "vision" / "vocabulary.json"
    refs_dir: Path | None = None  # sign reference recordings; default <data_dir>/sign_refs
    # The built frontend, served at / when present (the single-container deploy, Dockerfile in the repo root).
    static_dir: Path | None = None

    # Hosted for other people (a workshop or public demo): nothing anyone signs is kept, calls don't remember each
    # other, and the endpoints that train or delete everything are off.
    hosted: bool = False

    # Upload validation
    max_upload_mb: float = 30.0
    max_video_seconds: float = 8.0
    min_video_frames: int = 6
    max_image_side: int = 4096

    # Privacy: raw media is deleted after feature extraction unless the user consents.
    retain_media_with_consent: bool = True

    # Recognition
    # "auto": use the trained landmark classifier if present; demo fixtures only if demo_mode is on.
    demo_mode: bool = False
    sample_frames: int = 24
    dense_sample_frames: int = 48

    # Live translation (WebSocket /api/live)
    live_max_sessions: int = 2  # concurrent live streams; each runs MediaPipe on every frame
    live_max_frame_bytes: int = 1_500_000
    live_hand_confidence: float = 0.35  # MediaPipe hand detection/presence threshold for live video (0.5 lost a few WLASL signs)
    live_face_landmarks: bool = True  # lip points for the pretrained sign model; only computed on frames with a hand
    # The pretrained model's 250 signs come from a children's vocabulary app. Signs outside its everyday
    # conversation core (sign_model.CORE_SIGNS) get this prior weight; 1.0 treats all 250 alike.
    sign_other_weight: float = 0.1
    # Our own trained model is surer of itself, so it needs a lighter hand: on WLASL 0.3 kept everyday signs at 76% top-1
    # (same as 0.1) and lifted the others from 61% to 72%.
    sign_other_weight_trained: float = 0.3
    sign_crops: bool = True  # also score each sign trimmed at its start and end, and average (sign_model._probs)

    # Conversation mode (WebSocket /api/conversation)
    # corrections the signer makes adjust later guesses, and (when they leave "learn" on) save that sign's landmarks
    # as a training clip in personal_dir for scripts/train_sign_model.py
    learn_from_corrections: bool = True
    conversation_memory: bool = True  # the agent remembers facts, topics and open threads from call to call
    conversation_max_steps: int = 3  # LLM calls per turn: normally one reply; more only to fix a rejected call

    # Agent / harness limits
    agent_max_iterations: int = 5
    agent_max_recognition_runs: int = 4
    agent_max_clarifications: int = 1
    tool_timeout_s: float = 30.0
    request_timeout_s: float = 120.0

    # LLM planner (optional). "rule" uses the local policy planner only.
    llm_provider: Literal["auto", "workshop", "anthropic", "openrouter", "rule"] = "auto"
    anthropic_model: str = "claude-opus-5-5"
    openrouter_model: str = "openai/gpt-6-luna"
    # The conversation agent answers someone waiting on a live call; set these to a faster model for it (for example
    # claude-haiku-5-5 / anthropic/claude-haiku-5.5). Empty = the planner's model above.
    conversation_anthropic_model: str = ""
    conversation_openrouter_model: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    workshop_url: str = "https://nyu-workshop.adityasinghal.com/api/development"
    llm_timeout_s: float = 45.0

    # Keys use their conventional names (no ASL_ prefix); read in llm/providers.py.

    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    # also allowed: origins matching this (e.g. https://.*\\.netlify\\.app when the page is on a static host)
    cors_origin_regex: str = ""

    @model_validator(mode="after")
    def _hosted_keeps_nothing(self) -> "Settings":
        if self.hosted:
            self.conversation_memory = False
            self.learn_from_corrections = False
            self.retain_media_with_consent = False
        return self

    @property
    def keep_spellings(self) -> bool:
        """Whether practice spellings and recent spelling attempts are saved as landmarks (never when hosted)."""
        return not self.hosted

    @property
    def db_path(self) -> Path:
        return self.data_dir / "asl_bridge.sqlite3"

    @property
    def media_dir(self) -> Path:
        return self.data_dir / "media"

    @property
    def model_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def sign_refs_dir(self) -> Path:
        """Reference landmark recordings the agent's ASL replies are animated from (scripts/export_sign_refs.py)."""
        return self.refs_dir or self.data_dir / "sign_refs"

    @property
    def conversation_memory_path(self) -> Path:
        """What the conversation agent remembers between calls (facts, topics, open threads); on this computer only."""
        return self.data_dir / "conversation_memory.json"

    @property
    def personal_dir(self) -> Path:
        return self.data_dir / "personal"

    @property
    def sign_model_dir(self) -> Path:
        """The pretrained 250-sign model (scripts/download_sign_model.py)."""
        return self.assets_dir / "sign_model"

    @property
    def mediapipe_dir(self) -> Path:
        return self.assets_dir / "mediapipe"


@lru_cache
def get_settings() -> Settings:
    return Settings()
