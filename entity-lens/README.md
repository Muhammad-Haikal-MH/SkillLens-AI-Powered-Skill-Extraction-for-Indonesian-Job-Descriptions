# SkillLens

A small full-stack NER playground built with Next.js, FastAPI, and Docker Compose. It uses the supplied local BERT token-classification model and runs inference on CPU. There is no database, queue, authentication layer, or model download at runtime.

## Model and labels

The model bundle is in `backend/ai/model/`: `config.json`, `model.safetensors`, `tokenizer.json`, and `tokenizer_config.json`. The files provided in the project root had misleading extensions; they were identified by their contents, renamed to their actual roles, and moved here. The supplied model is a BERT token classifier with BIO labels `B-HSkill`/`I-HSkill`, `B-SSkill`/`I-SSkill`, and `B-Tech`/`I-Tech`. The API combines BIO token predictions into `HSkill`, `SSkill`, and `Tech` entities with original-text offsets. The config's stale label-count field was aligned to the seven classifier outputs.

Training resume files are separated under `backend/ai/training_artifacts/`; inference does not load them. They are excluded from Git and Docker contexts, including the large optimizer checkpoint. The runtime loads only the safe-tensors model weights and local tokenizer files, with network downloads disabled.

The inference implementation is in `backend/ai/inference.py`, behind the API adapter `backend/inference.py`. It uses the tokenizer's fast offset mappings, processes long input in overlapping 512-token windows, and keeps Python character offsets for the UI. The runtime uses CPU PyTorch to suit the VPS. If the model bundle is absent entirely, the clearly labeled rule-based demo mode remains available; an incomplete bundle returns a health error instead of silently switching modes.

The model weights are about 495 MB, which exceeds GitHub's regular-file size limit. The project tracks `model.safetensors` with Git LFS in `.gitattributes`, and CI checkout fetches LFS files. Install Git LFS before adding/committing this model (`git lfs install`); your Git host must allow LFS storage and bandwidth. Keep optimizer/training resume files out of the deployment image.

## Validation metrics

The model results provided for the validation set are entity-level metrics:

| Model | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| IndoBERT baseline | 76.47% | 76.98% | 76.72% |
| IndoBERT + label smoothing | 75.87% | 77.97% | 76.91% |

The reported 76.91% is **F1, not accuracy**. A separate accuracy score was not provided, and final test-set evaluation is pending.

## Requirements

- Python 3.12 (used by Docker and CI)
- Node.js 22 and npm
- Docker Engine with the Compose plugin (for Compose runs)

## Run locally without Docker

Start the API in one terminal:

```sh
cd backend
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --extra-index-url https://download.pytorch.org/whl/cpu torch==2.15.0
pip install -r requirements.txt
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Start the frontend in another terminal:

```sh
cd frontend
npm ci
```

Create `frontend/.env.local` with `NEXT_PUBLIC_API_URL=http://localhost:8000`, then run:

```sh
npm run dev
```

Open <http://localhost:3000>. The API docs are at <http://localhost:8000/docs>. Both services run independently. The API accepts text up to 10,000 characters.

## Run with Docker Compose

```sh
cp .env.example .env
docker compose up --build
```

Open <http://localhost:3000>. Compose publishes the frontend and API ports on localhost by default, on ports `3000` and `8000`, and checks API health before starting the frontend. Configure ports and the browser-facing API URL in `.env`. On a VPS behind Nginx, proxy `127.0.0.1:3000` to the frontend and `127.0.0.1:8000` to the API. For same-origin browser requests, set `NEXT_PUBLIC_API_URL=/api` before building, then proxy `/api/` to the backend with the `/api` prefix stripped. For example: `location /api/ { proxy_pass http://127.0.0.1:8000/; }` and `location / { proxy_pass http://127.0.0.1:3000; }`. This public browser URL is embedded into the frontend at build time, so rebuild the frontend after changing it. If the browser calls a separate API origin, set `NEXT_PUBLIC_API_URL` to that origin and add the site origin to `CORS_ORIGINS`. No VPS address or credentials are included here.

## API

`GET /health` returns the active inference mode and available entity labels. With the supplied model it reports `inference_mode: model` and `HSkill`, `SSkill`, `Tech`. `POST /predict` accepts JSON:

```json
{"text":"Saya menguasai Python dan komunikasi tim."}
```

It returns entities in the form `{"text":"Python","label":"Tech","start":15,"end":21}` inside the `entities` array. Offsets are zero-based Python character offsets with an exclusive `end`, so slicing the original text from `start` to `end` returns the entity text. Invalid, empty, or oversized input returns HTTP 422 with FastAPI validation details.

## Checks and CI

Run backend tests with `cd backend && pytest` and the frontend production build with `cd frontend && npm run build`. CI installs CPU-only PyTorch, runs the backend tests and frontend build, then builds the Docker images. It does not deploy. Configure Git LFS and a deployment workflow separately when preparing VPS deployment.
