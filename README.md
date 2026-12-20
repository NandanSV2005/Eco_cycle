# Smart AI Assistant for Waste Disposal Guidance (EcoCycle)

A full-stack web application helping citizens and municipal authorities identify, segregate, report, and manage solid waste responsibly using **MobileCLIP2-S0 (Local Offline ONNX)** paired with EcoCycle's canonical taxonomy, a **348-item** India BBMP-aligned disposal knowledge base, a unified visual prototype bank for bulky/non-waste items, and an administrative dispatch & analytics suite.

---

## 1. Project Overview

**EcoCycle** bridges citizens and municipal sanitation operations:
- **Citizens** upload or snap photos of waste items. **MobileCLIP2-S0 (Local ONNX)** identifies objects 100% offline using a Vision ONNX encoder, precomputed text embeddings, a calibrated numpy-only linear probe (`clip_linear_probe.npz`), and a unified visual prototype bank (`visual_prototypes.npz`) (requiring only `onnxruntime`, `numpy`, and `Pillow` — zero API keys, zero PyTorch at runtime). EcoCycle's backend deterministically maps the result through [`taxonomy.json`](backend/app/models_ml/taxonomy.json) into fine-grained classes and top-level streams (`Organic`, `Plastic`, `Paper`, `Glass`, `Metal`, `E-Waste`, `Hazardous`, `Other`) with India BBMP bin placement (`Wet`, `Dry Recyclable`, `Sanitary`, `E-Waste`, `Hazardous`, `Reject-to-Landfill`), enriches guidance from a **348-item** disposal knowledge base (with category-diverse search by item name without a photo), lets citizens flag misclassifications, and supports GPS-pinned pickup requests.
- **Municipal Administrators** sign in at `#admin-login` to access a dedicated Operations Suite: Overview KPIs & charts, Collection Requests dispatch queue with strict state transitions + CSV export, Waste Reports audit, real OpenStreetMap Geospatial Map (Leaflet), Waste & Feedback Analytics, User Role/Activation governance, Feedback review & export, and an immutable Audit Log.

---

## 2. Features

- **Local Offline MobileCLIP2-S0 Primary Engine (`AI_PROVIDER="clip"`)**: Zero-shot Vision ONNX encoder (`clip_vision_s0.onnx`, `43.72 MB`, `~22.7 ms` CPU latency, `~168.6 MB` ORT peak RSS) + precomputed `[41, 512]` text embeddings (`clip_text_embeddings.npy`). Ambiguous, blank, or multi-object scenes route safely to `Other` (`Confirmation Required`) and never default to `Organic`, while hazardous and e-waste candidates surface safety alerts. Works 100% offline with zero API keys or billing.
- **Pluggable Provider Architecture**: Supports `AI_PROVIDER=clip` (primary offline), `gemini` (optional Google Gemini Vision API), `onnx` (legacy `MobileNetV3-Large` ONNX engine retained for comparison), and `development`.
- **India BBMP-Aligned Taxonomy & Knowledge Base**: Canonical [`taxonomy.json`](backend/app/models_ml/taxonomy.json) and 333-item [`item_knowledge_base.json`](backend/app/data/item_knowledge_base.json) powering `GET /api/waste/search?q=`.
- **Human-in-the-Loop Feedback**: Citizens submit corrections via `POST /api/waste/reports/{id}/feedback`; admins approve/reject and export training folders via [`backend/ml/export_feedback.py`](backend/ml/export_feedback.py).
- **Real-Time Request Lifecycle**: `Submitted` -> `Accepted` -> `Scheduled` -> `Collected` -> `Completed` (or `Rejected` with required reason).
- **Security Hardening**: Production `JWT_SECRET_KEY` startup guard, `slowapi` login rate limiting (`5/minute`), active-account enforcement, sanitized HTTP 500 responses, security headers, strict CORS, and multi-stage non-root Docker build.
- **Verity Design Language UI**: Deep Navy, Warm Cream, and Coral glassmorphism UI with restrained Eco Green semantic tokens and a custom SVG Coral Eco-Bot mascot.

---

## 3. Architecture

```
├── src/                          # React 18 + Vite Frontend (Verity UI)
│   ├── styles/                   # Modular CSS tokens, base, layout, components, pages, admin
│   ├── components/
│   │   ├── ui/                   # Reusable component kit + SVG Coral Mascot
│   │   ├── admin/                # 8 Admin pages + collapsible AdminLayout
│   │   └── ...                   # Citizen pages (Scanner, ReportWaste w/ Leaflet, MyReports, LearnRecycle)
│   └── services/api.js           # Centralized API client
├── backend/                      # FastAPI + SQLAlchemy + Alembic Backend
│   ├── app/
│   │   ├── models_ml/            # taxonomy.json, clip_vision_s0.onnx, clip_text_embeddings.npy, waste_classifier.onnx
│   │   ├── data/                 # item_knowledge_base.json (333 items)
│   │   ├── models/               # User, WasteReport, CollectionRequest, ClassificationFeedback, AdminAuditLog, ItemKnowledgeBase
│   │   ├── routers/              # health, auth, waste, collection, admin_collection, admin
│   │   └── services/             # clip_classifier, gemini_classifier, waste_classifier (provider registry), knowledge_base, guidance, storage
│   ├── ml/                       # export_mobileclip_s0.py, clip_prompts.json, benchmark_clip_candidates.py, prepare_data.py, train.py
│   ├── alembic/                  # SQLite + PostgreSQL schema & data migrations
│   └── tests/                    # Automated Pytest suite (isolated SQLite test DB)
├── .github/workflows/ci.yml      # GitHub Actions (Alembic + Pytest + ESLint + Vite Build)
├── docker-compose.yml            # PostgreSQL + FastAPI container orchestration
└── render.yaml                   # Render deployment blueprint
```

---

## 4. Running on Localhost (Step-by-Step)

Open **two terminals** (one for the FastAPI backend, one for the React/Vite frontend).

### Prerequisites
- **Python 3.10+**
- **Node.js 18+** & **npm**

### Clone the Repository
```bash
git clone https://github.com/NandanSV2005/Eco_cycle.git
cd Eco_cycle
```

### Terminal 1 — Backend (FastAPI + MobileCLIP2-S0 ONNX)

#### Windows (PowerShell)
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

Copy-Item .env.example .env
# Edit backend/.env if needed (AI_PROVIDER="clip" works 100% offline with no API key)

alembic upgrade head
python -m app.seed_admin
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

#### macOS / Linux (Bash)
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Edit backend/.env if needed (AI_PROVIDER="clip" works 100% offline with no API key)

alembic upgrade head
python -m app.seed_admin
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### Terminal 2 — Frontend (React 18 + Vite)

#### Windows (PowerShell)
```powershell
npm install
Copy-Item .env.example .env   # Ensure VITE_API_URL=http://127.0.0.1:8000 (or http://localhost:8000)
npm run dev
```

#### macOS / Linux (Bash)
```bash
npm install
cp .env.example .env   # Ensure VITE_API_URL=http://127.0.0.1:8000 (or http://localhost:8000)
npm run dev
```

### Localhost URLs
| Service | URL |
|---|---|
| **Citizen Web App** | `http://localhost:5173` |
| **Administrator Login** | `http://localhost:5173/#admin-login` |
| **Backend API Docs (Swagger)** | `http://127.0.0.1:8000/docs` |
| **Health Check** | `http://127.0.0.1:8000/api/health` |

---

## 5. Environment Variables

Configure in `backend/.env` (never commit real secrets or passwords):

| Variable | Description |
|---|---|
| `ENVIRONMENT` | `development`, `test`, or `production` (production refuses weak/placeholder `JWT_SECRET_KEY`) |
| `DATABASE_URL` | SQLite (`sqlite:///./waste_management.db`) or PostgreSQL (`postgresql://...`) |
| `JWT_SECRET_KEY` | 32+ char cryptographic secret (`openssl rand -hex 32`) |
| `ADMIN_EMAIL` | Admin email used by `python -m app.seed_admin` |
| `ADMIN_PASSWORD` | Strong password (>= 10 chars, mixed case, digit, symbol) for `seed_admin` |
| `AI_PROVIDER` | `clip` (default offline MobileCLIP2-S0), `gemini` (cloud), `onnx` (legacy), or `development` |
| `CLIP_CONFIDENCE_THRESHOLD` | Minimum softmax confidence for MobileCLIP2-S0 before routing to `Other` (`0.42`) |
| `GEMINI_API_KEY` | Optional: Google AI Studio key only required when `AI_PROVIDER="gemini"` |
| `GEMINI_MODEL` | Optional: Gemini vision model (`gemini-2.5-flash`) |
| `GEMINI_TIMEOUT_SECONDS` | Optional: Request timeout for Gemini Vision calls (`25.0`) |
| `AI_MODEL_PATH` | Path to comparison ONNX model (`app/models_ml/waste_classifier.onnx`) |
| `AI_CONFIDENCE_THRESHOLD` | Minimum calibrated probability for ONNX provider before routing to `Other` (`0.60`) |
| `ENABLE_CLIP_VERIFIER` | Optional zero-shot verifier (`false` by default) |

### Obtaining a Gemini API Key (Google AI Studio)
1. Visit [Google AI Studio](https://aistudio.google.com/apikey) and sign in with your Google account.
2. Click **Create API key** and select or create a Google Cloud project.
3. Copy the generated key into `backend/.env` as `GEMINI_API_KEY=...` (keep `.env` untracked; never put it in `VITE_*` variables).

---

## 6. AI Provider, Taxonomy & Comparison

By default, EcoCycle boots offline with `AI_PROVIDER=clip` using `MobileCLIP2-S0` (`clip_vision_s0.onnx` + `clip_text_embeddings.npy`). `GET /api/health` exposes `provider`, `provider_available`, `configured_model`, and `model_loaded` without leaking secrets. If model artifacts are missing, uploads fail loudly with HTTP `503`. Run [`render.yaml`](render.yaml) with `--workers 1` on 512 MB containers so ORT peak RSS (~168.6 MB) fits comfortably.

To re-export `MobileCLIP2-S0` vision ONNX + updated prompt embeddings:
```bash
cd backend
HF_HUB_OFFLINE=1 ml/.venv/bin/python ml/export_mobileclip_s0.py
```

The legacy `MobileNetV3-Large` ONNX model ([`backend/app/models_ml/waste_classifier.onnx`](backend/app/models_ml/waste_classifier.onnx)) and [`GeminiVisionClassifier`](backend/app/services/gemini_classifier.py) remain intact for benchmarking and comparison (`AI_PROVIDER=onnx` or `gemini`). To retrain the legacy MobileNetV3 baseline:
```bash
cd backend
python3 -m venv ml/.venv && source ml/.venv/bin/activate
pip install -r requirements-dev.txt
python ml/prepare_data.py --output-dir ml/data/processed --augment-clutter
python ml/train.py --config ml/config.yaml
```
See [`backend/ml/README.md`](backend/ml/README.md) and [`backend/ml/EVAL.md`](backend/ml/EVAL.md) for dataset licenses, metrics, and feedback export instructions.

---

## 7. Testing & CI

```bash
# Backend test suite (104 offline unit/integration tests pass without API keys; 1 opt-in live Gemini smoke test skipped by default)
cd backend && source .venv/bin/activate && pytest -v

# Frontend lint & build
npm run lint
npm run build
```

---

## 8. Deployment

- **Docker Compose**: Set `POSTGRES_PASSWORD`, `JWT_SECRET_KEY`, `ADMIN_EMAIL`, and `ADMIN_PASSWORD` in your environment, then run `docker compose up --build -d`.
- **Render**: Use [`render.yaml`](render.yaml) (runs `pip install -r requirements.txt && alembic upgrade head` and starts Uvicorn; configure `ADMIN_EMAIL`/`ADMIN_PASSWORD` in Render dashboard if running `python -m app.seed_admin`).
