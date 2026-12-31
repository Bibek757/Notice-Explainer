"""FastAPI backend for the Notice Saathi React frontend."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag import Retriever
from utils import (
    MAX_UPLOAD_BYTES,
    NoticeResult,
    chat_followup,
    explain_notice,
    image_to_text,
    pdf_to_text,
)

app = FastAPI(title="Notice Saathi API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

retriever = Retriever()


class ExplainRequest(BaseModel):
    notice: str = ""
    language: Literal["English", "Simple Nepali"] = "English"
    level: Literal["Simple", "Normal"] = "Simple"
    length: Literal["Short", "Detailed"] = "Short"


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[ChatTurn] = Field(default_factory=list)
    notice: str = ""
    result: Optional[dict[str, Any]] = None
    language: Literal["English", "Simple Nepali"] = "English"
    level: Literal["Simple", "Normal"] = "Simple"


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/extract")
async def extract_file(file: UploadFile = File(...)) -> dict[str, Any]:
    """Extract text from an uploaded image or PDF."""
    filename = file.filename or "upload"
    suffix = Path(filename).suffix.lower() or ".bin"
    content = await file.read()
    if len(content) >= MAX_UPLOAD_BYTES:
        return {
            "ok": False,
            "text": "",
            "error": "File must be smaller than 10 MB. Use a smaller file.",
        }

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        if suffix == ".pdf":
            return pdf_to_text(tmp_path)
        return image_to_text(tmp_path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


@app.post("/api/explain")
def explain(req: ExplainRequest) -> dict[str, Any]:
    """Explain a notice and return structured JSON."""
    out = explain_notice(
        req.notice,
        retriever,
        language=req.language,
        level=req.level,
        length=req.length,
    )
    if not out["ok"]:
        return {"ok": False, "result": None, "error": out["error"]}
    res: NoticeResult = out["result"]
    return {"ok": True, "result": res.model_dump(), "error": None}


@app.post("/api/chat")
def chat(req: ChatRequest) -> dict[str, str]:
    """Answer a follow-up question about an explained notice."""
    parsed_result = NoticeResult.model_validate(req.result) if req.result else None
    history = [{"role": t.role, "content": t.content} for t in req.history]
    answer = chat_followup(
        req.message,
        history,
        req.notice,
        parsed_result,
        retriever,
        language=req.language,
        level=req.level,
    )
    return {"answer": answer}


DIST_DIR = Path(__file__).parent / "frontend" / "dist"
if DIST_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(DIST_DIR), html=True), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)
