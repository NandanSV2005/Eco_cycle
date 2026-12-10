from functools import lru_cache
from pathlib import Path
from typing import List, Union, Optional
from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


ALLOWED_ENVIRONMENTS = {"development", "production", "test"}

INSECURE_JWT_MARKERS = (
    "supersecret",
    "replace_with",
    "changeme",
    "dev-secret",
    "dev-only",
    "insecure",
    "placeholder",
    "<set_in_env",
)


def validate_production_security(settings_obj: "Settings") -> None:
    """Ensure production deployments never run with missing, short, or placeholder JWT secrets."""
    if (settings_obj.ENVIRONMENT or "").strip().lower() != "production":
        return

    secret = (settings_obj.JWT_SECRET_KEY or "").strip()
    if not secret or len(secret) < 32:
        raise ValueError(
            "JWT_SECRET_KEY must be set to a cryptographically strong value of at least "
            "32 characters when ENVIRONMENT='production'."
        )

    lowered = secret.lower()
    for marker in INSECURE_JWT_MARKERS:
        if marker in lowered:
            raise ValueError(
                f"JWT_SECRET_KEY contains forbidden placeholder/insecure text ('{marker}') "
                "and cannot be used when ENVIRONMENT='production'."
            )


class Settings(BaseSettings):
    PROJECT_NAME: str = "Smart Waste Management API"
    VERSION: str = "0.2.0"
    API_V1_STR: str = "/api"
    ENVIRONMENT: str = "development"
    DATABASE_URL: str = "sqlite:///./waste_management.db"

    # CORS & Web
    FRONTEND_URL: str = "http://localhost:3000"
    CORS_ORIGINS: Union[List[str], str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ]

    # JWT Authentication (dev-only default; production startup strictly enforces a strong secret)
    JWT_SECRET_KEY: str = "dev-only-insecure-jwt-key-change-before-production"
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24  # 24 hours

    # Initial Admin Seed (no weak hardcoded password; must be supplied via env for seeding)
    ADMIN_NAME: str = "System Administrator"
    ADMIN_EMAIL: Optional[str] = None
    ADMIN_PASSWORD: Optional[str] = None

    # File Upload Settings
    UPLOAD_DIR: str = "uploads"
    MAX_UPLOAD_SIZE: Optional[int] = 5242880  # 5 MB in bytes (or pass in env)
    MAX_UPLOAD_SIZE_MB: int = 5
    ALLOWED_IMAGE_EXTENSIONS: List[str] = [".jpg", ".jpeg", ".png", ".webp"]
    ALLOWED_IMAGE_MIME_TYPES: List[str] = [
        "image/jpeg",
        "image/png",
        "image/webp",
    ]

    # AI / ML Classifier Configuration
    AI_PROVIDER: str = "clip"  # Primary offline: "clip" | alternatives: "gemini", "onnx", "development"
    CLIP_ONNX_FILENAME: str = "clip_vision_s0.onnx"
    CLIP_EMBEDDINGS_FILENAME: str = "clip_text_embeddings.npy"
    CLIP_MODEL_CARD_FILENAME: str = "clip_model_card.json"
    CLIP_LINEAR_PROBE_FILENAME: str = "clip_linear_probe.npz"
    CLIP_CONFIDENCE_THRESHOLD: float = 0.42
    CLIP_ENABLE_TTA: bool = True
    CLIP_ENABLE_MULTICROP: bool = False
    GEMINI_API_KEY: Optional[str] = None
    GEMINI_MODEL: str = "gemini-2.5-flash"
    GEMINI_TIMEOUT_SECONDS: float = 25.0
    GEMINI_MAX_IMAGE_SIDE: int = 1024
    AI_CONFIDENCE_THRESHOLD: float = 0.60
    AI_MODEL_PATH: Optional[str] = "app/models_ml/waste_classifier.onnx"
    IMAGE_INPUT_SIZE: int = 224
    ENABLE_CLIP_VERIFIER: bool = False

    @property
    def max_upload_bytes(self) -> int:
        """Returns max upload size in bytes."""
        if self.MAX_UPLOAD_SIZE is not None:
            if self.MAX_UPLOAD_SIZE > 1024:
                return self.MAX_UPLOAD_SIZE
            return self.MAX_UPLOAD_SIZE * 1024 * 1024
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    @property
    def upload_path(self) -> Path:
        """Returns the absolute Path to the uploads directory and ensures it exists."""
        base_dir = Path(__file__).resolve().parent.parent
        path = base_dir / self.UPLOAD_DIR
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def cors_origins_list(self) -> List[str]:
        origins = list(self.CORS_ORIGINS) if isinstance(self.CORS_ORIGINS, list) else [self.CORS_ORIGINS]
        if self.FRONTEND_URL and self.FRONTEND_URL not in origins:
            origins.append(self.FRONTEND_URL)
        # Exclude wildcard '*' for strict CORS in production
        return [o for o in origins if o != "*"]

    @field_validator("ENVIRONMENT", mode="before")
    @classmethod
    def validate_environment(cls, v: str) -> str:
        env = (v or "development").strip().lower()
        if env not in ALLOWED_ENVIRONMENTS:
            raise ValueError(
                f"Invalid ENVIRONMENT '{env}'. Expected one of: {', '.join(sorted(ALLOWED_ENVIRONMENTS))}."
            )
        return env

    @field_validator("AI_PROVIDER", mode="before")
    @classmethod
    def validate_ai_provider(cls, v: str) -> str:
        prov = (v or "clip").strip().lower()
        if prov not in {"clip", "gemini", "onnx", "development"}:
            raise ValueError("Invalid AI_PROVIDER. Expected 'clip', 'gemini', 'onnx', or 'development'.")
        return prov

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def assemble_cors_origins(cls, v: Union[str, List[str]]) -> List[str]:
        if isinstance(v, str):
            return [i.strip() for i in v.split(",") if i.strip()]
        return v

    @model_validator(mode="after")
    def _enforce_production_security(self) -> "Settings":
        validate_production_security(self)
        return self

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


@lru_cache()
def get_settings() -> Settings:
    return Settings()
