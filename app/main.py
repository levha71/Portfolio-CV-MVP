"""Portfolio-CV-MVP: local 1:1 verification with the original lightweight pipeline."""
from contextlib import asynccontextmanager
from pathlib import Path
import os
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.responses import FileResponse
from app.api.routes import verification, decision_settings
ROOT = Path(__file__).resolve().parents[1]
os.environ["UKZ17_MODEL_DIR"] = os.environ.get("PORTFOLIO_MODEL_DIR", str(ROOT / "models"))
@asynccontextmanager
async def lifespan(app):
    # Load and verify all three pinned weights before reporting successful startup.
    verification.get_local_service()
    yield
app = FastAPI(title="Portfolio-CV-MVP", version="0.1.0", lifespan=lifespan,
              description="Local portfolio demonstration: reference photo versus video, lightweight ONNX models.")
app.include_router(verification.router)
app.include_router(decision_settings.router)
@app.get("/healthz")
def healthz():
    return {"status":"ok", "service":"Portfolio-CV-MVP", "version":"0.1.0"}
@app.get("/ready")
def ready():
    verification.get_local_service()
    return {"status":"ready", "models":["SCRFD-500M", "MobileFaceNet", "MiniFASNetV2"]}
class Frontend(StaticFiles):
    async def get_response(self, path, scope):
        if path in ("", ".", "settings"):
            return FileResponse(ROOT / "frontend/index.html")
        return await super().get_response(path, scope)
if (ROOT / "frontend").is_dir():
    app.mount("/", Frontend(directory=ROOT / "frontend", html=True), name="frontend")
