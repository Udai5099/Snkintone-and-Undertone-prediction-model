# Deployment Guide

This project is ready to deploy as a containerized Flask service.

## 1) Push to GitHub

Push these files/folders:
- `webapp/`
- `skinToneCNN/`
- `undertoneSvm/`
- `requirements.txt`
- `Dockerfile`
- `Procfile`

Keep `webapp/.env` local (already ignored).

## 2) Render (recommended)

1. Create a **Web Service** on Render.
2. Connect your GitHub repo.
3. Environment: **Docker** (Render auto-detects `Dockerfile`).
4. Add environment variables:
   - `GEMINI_API_KEY` = your key
   - `GEMINI_MODEL` = `gemini-2.0-flash-lite` (or another valid model)
   - Optional:
     - `GEMINI_MAX_RETRIES=3`
     - `GEMINI_BACKOFF_SECONDS=1.0`
     - `RECOMMENDATION_CACHE_TTL_SEC=900`
5. Deploy.

## 3) Railway (alternative)

1. New Project -> Deploy from GitHub repo.
2. Railway detects `Dockerfile`.
3. Add the same environment variables.
4. Deploy.

## 4) Verify after deploy

- Open the service URL.
- Upload a face image.
- Confirm prediction + recommendations work.

## Notes

- If Gemini fails/rate-limits, app falls back to local recommendations.
- The app can run with Haar face detection fallback if DNN caffemodel is unavailable.
