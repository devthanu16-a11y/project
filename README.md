# Geo-Aware Multimodal AI – Rice Plant Disease Risk Prediction & Agricultural Advisory

A full-stack agricultural AI platform that combines **deep learning rice leaf disease classification** (`MobileNetV3-Large` & `EfficientNet-B0`), **automatic EXIF + OCR geolocation extraction**, **historical disease proximity search**, **real-time weather suitability evaluation**, and **evidence-based Retrieval-Augmented Generation (RAG) farmer advisory**.

---

## Key Capabilities

1. **Image Disease Diagnosis (`Analyze`)**
   - Upload `JPG`, `JPEG`, or `PNG` plant images via drag-and-drop or file selection.
   - Automatically inspects embedded EXIF GPS metadata and printed GPS watermark text via OCR (`EasyOCR` / Pillow) to populate location fields (address, Plus Code, coordinates, village/town, district, state, PIN code, country, capture date/time).
   - Supports manual location entry, place search, reverse geocoding, interactive Leaflet map pin placement, and conflict resolution before analysis.
   - Runs a 5-stage analysis pipeline returning visual diagnosis, class probabilities, causal analysis, nearby historical outbreak reports, weather suitability, prevention strategies, separated nutrient vs. treatment recommendations, and official agricultural references.

2. **Video Disease Analysis (`Video Analysis`)**
   - Upload field inspection videos (`MP4`, `MOV`, `WEBM`).
   - Samples representative frames (`OpenCV`), aggregates frame-level disease predictions and consensus confidence, and links findings with confirmed observation coordinates to produce a complete advisory report.

3. **Model Training & Evaluation Dashboard (`Model Dashboard`)**
   - Displays dataset split statistics, per-epoch accuracy/loss history, `MobileNetV3-Large` vs. `EfficientNet-B0` comparison metrics, confusion matrix, and training curves served directly from backend training artifacts.

4. **Analysis History (`Analysis History`)**
   - Combines saved session reports and backend advisory history with full modal inspection and JSON report export.

---

## Disease Classes & Model Summary

Trained on 6 rice leaf classes ([`class_names.json`](backend/models/rice_disease/class_names.json)):

1. **Bacterial Leaf Blight**
2. **Brown Spot**
3. **Healthy Rice Leaf**
4. **Leaf Blast**
5. **Leaf scald**
6. **Sheath Blight**

### Trained Model Configuration ([`model_config.json`](backend/models/rice_disease/model_config.json) & [`training_metrics.json`](backend/models/rice_disease/training_metrics.json))

| Metric / Setting | Value |
|---|---|
| **Selected Architecture** | `MobileNetV3-Large` (compared against `EfficientNet-B0`) |
| **Input Resolution** | `224 x 224` (ImageNet mean/std normalization) |
| **Dataset Split** | `2,682` train / `575` validation / `572` test (`3,829` images total) |
| **MobileNetV3-Large Validation Accuracy** | `88.70%` |
| **MobileNetV3-Large Test Accuracy** | `86.01%` (`F1 weighted: 0.8591`) |

---

## Project Structure

```text
palnt/
├── .gitignore
├── package.json                               # Workspace helper scripts
├── README.md                                  # Project documentation
├── backend/
│   ├── .env.example                           # Backend environment template
│   ├── requirements.txt                       # Python dependencies
│   ├── app/
│   │   ├── main.py                            # FastAPI entry point & CORS config
│   │   ├── api/endpoints.py                   # REST API endpoints
│   │   ├── core/config.py                     # Settings & environment configuration
│   │   ├── models/schemas.py                  # Pydantic request/response schemas
│   │   ├── ml/
│   │   │   ├── dataset_utils.py               # Dataset inspection & preprocessing
│   │   │   └── train_and_evaluate.py          # CNN training & evaluation pipeline
│   │   └── services/
│   │       ├── advisory_service.py            # Structured farmer advisory engine
│   │       ├── analysis_orchestrator.py       # End-to-end multimodal orchestration
│   │       ├── cloudinary_service.py          # Media storage integration
│   │       ├── exif_service.py                # EXIF GPS & timestamp extractor
│   │       ├── firebase_service.py            # Firestore persistence & fallback store
│   │       ├── geocoding_service.py           # Forward/reverse geocoding
│   │       ├── gps_service.py                 # Coordinate validation & Haversine distance
│   │       ├── historical_service.py          # Nearby historical outbreak search
│   │       ├── knowledge_base.py              # Structured agronomic knowledge base
│   │       ├── ml_service.py                  # PyTorch inference service
│   │       ├── ocr_service.py                 # Image text / GPS watermark OCR parser
│   │       ├── rag_service.py                 # Qdrant + Gemini agronomic RAG synthesis
│   │       ├── risk_service.py                # Multimodal disease risk scoring
│   │       ├── video_service.py               # OpenCV frame sampling & aggregation
│   │       └── weather_service.py             # Open-Meteo microclimate & suitability
│   ├── models/rice_disease/                   # Saved weights, metrics, confusion matrix & curves
│   └── tests/                                 # Integration, OCR, advisory & ML test scripts
└── frontend/
    ├── .env.example                           # Frontend environment template
    ├── package.json                           # Next.js 14, React 18, Tailwind CSS, Leaflet, Lucide
    ├── public/images/                         # UI static assets
    └── src/
        ├── app/
        │   ├── globals.css                    # Tailwind theme tokens
        │   ├── layout.tsx                     # Root application layout
        │   └── page.tsx                       # Main SaaS workspace (Analyze, Video, Models, History)
        ├── components/
        │   ├── AnalysisHistorySection.tsx     # Report history list & modal viewer
        │   ├── DiseaseResultsDashboard.tsx    # Sections A–G disease & farmer advisory UI
        │   ├── LeafletMap.tsx                 # Interactive geolocation map
        │   ├── ModelDashboardSection.tsx      # Real training metrics & artifacts view
        │   └── VideoAnalysisSection.tsx       # Video upload, frame consensus & geo workflow
        └── lib/
            └── api.ts                         # Typed FastAPI client
```

---

## Technology Stack

- **Frontend:** Next.js 14 (App Router), React 18, TypeScript, Tailwind CSS, Lucide Icons, Leaflet
- **Backend:** Python, FastAPI, Uvicorn, Pydantic v2
- **Computer Vision & OCR:** PyTorch, Torchvision (`MobileNetV3-Large`, `EfficientNet-B0`), OpenCV, Pillow, EasyOCR
- **Geospatial & Weather:** Haversine spatial filtering, Nominatim/OpenStreetMap geocoding, Open-Meteo REST API
- **RAG, Advisory & Persistence:** Qdrant Cloud, Google Gemini, LangChain Core, Cloudinary, Firebase Firestore

---

## Getting Started

### 1. Configure Environment Variables

Copy the templates and add your own keys (`.env` and `.env.local` are excluded from Git):

```powershell
Copy-Item backend\.env.example backend\.env
Copy-Item frontend\.env.example frontend\.env.local
```

Populate `backend/.env` with your API credentials (`GEMINI_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`, `CLOUDINARY_*`, `FIREBASE_PROJECT_ID`) and set `NEXT_PUBLIC_API_URL=http://localhost:8000/api` in `frontend/.env.local`.

### 2. Install Dependencies

```powershell
# Backend
pip install -r backend/requirements.txt

# Frontend
npm install --prefix frontend
```

### 3. Run Locally

```powershell
# Start FastAPI backend (http://127.0.0.1:8000)
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload

# Start Next.js frontend (http://localhost:3000)
npm run dev --prefix frontend
```

Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

---

## Deploying to Render

This repository includes a [`render.yaml`](render.yaml) Render Blueprint defining both services (`plant-disease-backend` and `plant-disease-frontend`):

1. **One-Click Blueprint Deploy:**
   - Open Render: `https://dashboard.render.com/blueprint/new?repo=https://github.com/devthanu16-a11y/project`
   - Enter the prompted backend environment keys (`GEMINI_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`, `CLOUDINARY_*`, `FIREBASE_PROJECT_ID`).
   - Click **Apply** to build and launch both web services.

2. **Blueprint Highlights:**
   - **Backend (`plant-disease-backend`):** Uses Docker ([`backend/Dockerfile`](backend/Dockerfile)) on Python 3.11 with `tesseract-ocr`, `tesseract-ocr-eng`, OpenCV system libraries, PyTorch CPU wheels (`https://download.pytorch.org/whl/cpu`), health check `/api/health`, and `ALLOW_RENDER_ORIGINS=true` for `*.onrender.com` CORS support.
   - **Frontend (`plant-disease-frontend`):** Builds Next.js 14 on Node `20` and automatically wires `NEXT_PUBLIC_API_URL` from the backend service host.

> Note: Render's `free` tier provides 512 MB RAM and sleeps after 15 minutes of inactivity. Upgrading the backend service to `Starter` or higher provides faster warm responses and additional memory for concurrent image/video inference.

---

## Verification & Build Commands

```powershell
# Run backend verification tests
python backend/tests/test_ocr_location_extraction.py
python backend/tests/test_advisory_module.py
python backend/tests/test_api_integration.py

# Frontend TypeScript check & production build
frontend\node_modules\.bin\tsc.cmd --noEmit -p frontend\tsconfig.json
npm run build --prefix frontend
```

---

## Notes

- The raw `dataset/` image directory (~1 GB) is excluded via `.gitignore` and not committed to version control.
- Trained `.pth` checkpoints and evaluation charts under `backend/models/rice_disease/` are included so inference and the Model Dashboard work out of the box.
