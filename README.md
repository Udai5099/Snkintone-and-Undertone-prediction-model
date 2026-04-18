# Skintone and Undertone Prediction + Product Suggestions

This project predicts:
- **Skin tone** using a CNN model
- **Undertone** using an SVM model

Then it generates skincare product suggestions (Gemini API with fallback logic).

## Project Structure

- `webapp/` Flask app (UI + API)
- `skinToneCNN/` skin tone CNN assets/checkpoints
- `undertoneSvm/` undertone SVM model/pipeline
- `Dockerfile`, `Procfile`, `requirements.txt` deployment files

## Features

- Upload a face image from browser
- Skin tone prediction (CNN)
- Undertone prediction (SVM)
- Recommendation generation via Gemini
- Retry + backoff for API rate-limit/server errors
- In-memory caching for repeated recommendation requests
- Secure log masking for API keys
- Local fallback recommendations when Gemini is unavailable

## Local Run

### 1) Create and activate environment (example)

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

### 2) Install dependencies

```powershell
pip install -r requirements.txt
```

### 3) Add env variables

Create `webapp/.env`:

```env
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-2.0-flash-lite
GEMINI_MAX_RETRIES=3
GEMINI_BACKOFF_SECONDS=1.0
RECOMMENDATION_CACHE_TTL_SEC=900
```

### 4) Start app

```powershell
python webapp/app.py
```

Open: `http://127.0.0.1:5000`

## API

### `POST /api/predict`

Form-data:
- `image` (file)

Response includes:
- `skin_tone`
- `undertone`
- `recommendations`

## Deployment

Deployment files are included for container platforms:
- `Dockerfile`
- `Procfile`

