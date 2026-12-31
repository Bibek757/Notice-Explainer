"""LLM calls, JSON parsing, validation, guardrails."""
from __future__ import annotations

import base64
import io
import json
import os
import re
from typing import Literal, Optional

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError, field_validator

import prompts
from rag import Retriever, format_glossary

load_dotenv()

MAX_NOTICE_CHARS = 6000
MIN_NOTICE_CHARS = 8
MAX_ATTEMPTS = 3
MAX_IMAGE_SIDE = 1600
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PDF_OCR_PAGES = 10
CHAT_HISTORY_TURNS = 6

PROVIDERS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "default_model": "qwen/qwen3.8-27b",
        "default_vision_model": "qwen/qwen3.8-27b",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "key_env": "OPENROUTER_API_KEY",
        "default_model": "meta-llama/llama-3.3-70b-instruct:free",
        "default_vision_model": "meta-llama/llama-4-scout:free",
    },
}

DocType = Literal[
    "bank", "tax", "government", "college", "utility", "insurance",
    "employment", "legal", "health", "digital_payment", "other",
]


# ---------------------------------------------------------------- schema
# Store a required action from a notice and its deadline, if one is stated.
class ActionItem(BaseModel):

    action: str = Field(min_length=1)
    deadline: Optional[str] = None

    # Convert blank or placeholder deadline values to None.
    @field_validator("deadline")
    @classmethod
    def _clean_deadline(cls, v):
        if v is None:
            return None
        v = v.strip()
        return None if v.lower() in {"", "null", "none", "not stated", "n/a"} else v


# Store a difficult term, its explanation, and whether it came from the glossary.
class Term(BaseModel):

    term: str = Field(min_length=1)
    meaning: str = Field(min_length=1)
    from_glossary: bool = False


# Define the validated structured output for an explained notice.
class NoticeResult(BaseModel):

    is_notice: bool
    document_type: DocType
    summary: str = Field(min_length=1)
    urgency: Literal["low", "medium", "high"]
    action_items: list[ActionItem] = []
    difficult_terms: list[Term] = []
    warnings: list[str] = []


# ---------------------------------------------------------------- client
# Create the configured API client and select its text or vision model.
def get_client_and_model(vision: bool = False) -> tuple[OpenAI, str]:
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    if provider not in PROVIDERS:
        raise RuntimeError(f"LLM_PROVIDER must be one of {list(PROVIDERS)}")
    cfg = PROVIDERS[provider]
    key = os.getenv(cfg["key_env"])
    if not key:
        raise RuntimeError(
            f"Missing {cfg['key_env']}. Copy .env.example to .env and add your key."
        )
    if vision:
        model = os.getenv("VISION_MODEL") or cfg["default_vision_model"]
    else:
        model = os.getenv("LLM_MODEL") or cfg["default_model"]
    return OpenAI(base_url=cfg["base_url"], api_key=key), model


# Send chat messages to the configured model and return its text response.
def call_llm(messages: list[dict], json_mode: bool = False, temperature: float = 0.1) -> str:
    client, model = get_client_and_model()
    kwargs = dict(model=model, messages=messages, temperature=temperature, max_tokens=1500)
    if json_mode:
        try:
            resp = client.chat.completions.create(
                response_format={"type": "json_object"}, **kwargs
            )
            return resp.choices[0].message.content or ""
        except Exception as exc:  # some models reject json mode; fall back to plain
            if "response_format" not in str(exc).lower() and "json" not in str(exc).lower():
                raise
    resp = client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content or ""


# ---------------------------------------------------------------- parsing
# Extract one JSON object from model output, even if it includes code fences or extra text.
def extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in reply")
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : i + 1])
    raise ValueError("Unbalanced JSON in reply")


# Extract a JSON object from model output and validate its fields.
def parse_and_validate(raw: str) -> NoticeResult:
    return NoticeResult.model_validate(extract_json(raw))


# ---------------------------------------------------------------- guardrails
INJECTION_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|above|prior) (instructions|rules)",
    r"disregard (all |any )?(the )?(previous|above|prior)",
    r"you are now",
    r"system prompt",
    r"say (that )?this (is|notice is) (safe|genuine|real)",
    r"(give|output|return) (me )?(a )?(score|rating) of",
    r"reveal (your|the) (prompt|instructions)",
]


# Check whether text matches patterns commonly used as AI instructions.
def detect_injection(text: str) -> bool:
    low = text.lower()
    return any(re.search(p, low) for p in INJECTION_PATTERNS)


# Normalize punctuation and whitespace so deadline strings can be compared.
def _norm(s: str) -> str:
    return re.sub(r"[\s,.:;\-]+", "", s.lower())


# Warn when an output deadline cannot be found in the original notice.
def check_deadlines_grounded(result: NoticeResult, notice: str) -> list[str]:
    warns = []
    n = _norm(notice)
    for item in result.action_items:
        if not item.deadline:
            continue
        d = _norm(item.deadline)
        if d in n:
            continue
        digits = re.findall(r"[0-9०-९]+", item.deadline)
        if digits and all(x in notice for x in digits):
            continue
        warns.append(f"Deadline '{item.deadline}' was not found word-for-word in the notice. Check the original.")
    return warns


# Trim notice text, enforce its character limit, and return any warnings.
def clean_input(notice: str) -> tuple[str, list[str]]:
    notice = (notice or "").strip()
    warns = []
    if len(notice) > MAX_NOTICE_CHARS:
        notice = notice[:MAX_NOTICE_CHARS]
        warns.append(f"Notice was longer than {MAX_NOTICE_CHARS} characters and was cut.")
    return notice, warns


# ---------------------------------------------------------------- main features
# Apply the selected language, reading level, and length to the base prompt.
def build_system_prompt(language: str, level: str, length: str) -> str:
    return prompts.SYSTEM_PROMPT.format(
        language_rule=prompts.LANGUAGE_RULES[language],
        level_rule=prompts.LEVEL_RULES[level],
        length_rule=prompts.LENGTH_RULES[length],
    )


# Retrieve glossary context and return the validated explanation plus status details.
# Tests can pass a fake `llm` function instead of making a live API call.
def explain_notice(
    notice: str,
    retriever: Retriever,
    language: str = "English",
    level: str = "Simple",
    length: str = "Short",
    llm=call_llm,
) -> dict:
    notice, input_warns = clean_input(notice)
    if len(notice) < MIN_NOTICE_CHARS:
        return {"ok": False, "result": None, "error": "Paste a notice first (too short).",
                "hits": [], "attempts": 0, "raw": ""}

    hits = retriever.retrieve(notice)
    messages = [
        {"role": "system", "content": build_system_prompt(language, level, length)},
        {"role": "user", "content": prompts.USER_TEMPLATE.format(
            glossary=format_glossary(hits), notice=notice)},
    ]

    raw, last_error = "", ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            raw = llm(messages, json_mode=True)
            result = parse_and_validate(raw)
        except (ValueError, ValidationError) as exc:
            last_error = str(exc)[:400]
            messages = messages + [
                {"role": "assistant", "content": raw or "(empty)"},
                {"role": "user", "content": prompts.RETRY_TEMPLATE.format(error=last_error)},
            ]
            continue
        except Exception as exc:  # network, auth, rate limit
            return {"ok": False, "result": None, "error": f"API error: {exc}",
                    "hits": hits, "attempts": attempt, "raw": raw}

        # code-level guardrails on top of the prompt
        result.warnings = list(result.warnings) + input_warns
        if detect_injection(notice) and not any("instruction" in w.lower() for w in result.warnings):
            result.warnings.append("The notice contains text that tries to give instructions to an AI. It was ignored.")
        if not result.is_notice:
            result.action_items, result.difficult_terms = [], []
            result.urgency = "low"
        result.warnings += check_deadlines_grounded(result, notice)
        return {"ok": True, "result": result, "error": None, "hits": hits,
                "attempts": attempt, "raw": raw}

    return {"ok": False, "result": None,
            "error": f"Model did not return valid JSON after {MAX_ATTEMPTS} tries. Last problem: {last_error}",
            "hits": hits, "attempts": MAX_ATTEMPTS, "raw": raw}


# Answer using the notice, its explanation, related glossary entries, and recent chat.
def chat_followup(
    question: str,
    history: list[dict],
    notice: str,
    result: Optional[NoticeResult],
    retriever: Retriever,
    language: str = "English",
    level: str = "Simple",
    llm=call_llm,
) -> str:
    if not notice.strip() or result is None:
        return "Explain a notice first in the Explain tab, then ask questions here."
    question = (question or "").strip()
    if not question:
        return "Type a question."

    hits = retriever.retrieve(f"{question} {notice[:500]}", k=4)
    system = prompts.CHAT_SYSTEM_PROMPT.format(
        language_rule=prompts.LANGUAGE_RULES[language],
        level_rule=prompts.LEVEL_RULES[level],
    )
    context = prompts.CHAT_CONTEXT_TEMPLATE.format(
        notice=notice[:MAX_NOTICE_CHARS],
        explanation=result.model_dump_json(indent=1),
        glossary=format_glossary(hits),
    )
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": context},
                {"role": "assistant", "content": "Understood. Ask your question."}]
    for turn in history[-CHAT_HISTORY_TURNS * 2:]:
        content = turn.get("content", "")
        if isinstance(content, list):  # gradio may send content blocks
            content = " ".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
        if turn.get("role") in {"user", "assistant"} and content:
            messages.append({"role": turn["role"], "content": content})
    messages.append({"role": "user", "content": question})
    try:
        return llm(messages, json_mode=False, temperature=0.2).strip()
    except Exception as exc:  # noqa: BLE001
        return f"API error: {exc}"


# ---------------------------------------------------------------- image input
# Validate, orient, resize, and encode an image before sending it to the vision API.
def prepare_image(path: str) -> str:
    from PIL import Image, ImageOps, UnidentifiedImageError

    if os.path.getsize(path) >= MAX_UPLOAD_BYTES:
        raise ValueError("Image must be smaller than 10 MB. Use a smaller photo.")
    try:
        img = Image.open(path)
        img = ImageOps.exif_transpose(img)  # fix phone photos rotated by EXIF
    except UnidentifiedImageError as exc:
        raise ValueError("File is not a valid image.") from exc
    img = img.convert("RGB")
    img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# Ask the configured vision model to transcribe the text in an image.
def call_vision(data_url: str) -> str:
    client, model = get_client_and_model(vision=True)
    resp = client.chat.completions.create(
        model=model,
        temperature=0,
        max_tokens=2000,
        messages=[{"role": "user", "content": [
            {"type": "text", "text": prompts.VISION_PROMPT},
            {"type": "image_url", "image_url": {"url": data_url}},
        ]}],
    )
    return resp.choices[0].message.content or ""


# Transcribe an uploaded image and return its text or an error.
def image_to_text(path: str, vision=call_vision) -> dict:
    if not path:
        return {"ok": False, "text": "", "error": "Upload an image first."}
    try:
        data_url = prepare_image(path)
        text = vision(data_url).strip()
    except ValueError as exc:
        return {"ok": False, "text": "", "error": str(exc)}
    except Exception as exc:  # noqa: BLE001  network, auth, wrong model name
        return {"ok": False, "text": "", "error":
                f"Vision API error: {exc}. Check VISION_MODEL in .env (see README)."}
    if not text or text.upper().startswith("NO_TEXT"):
        return {"ok": False, "text": "", "error": "No readable text found in the image. Try a clearer, closer photo."}
    return {"ok": True, "text": text, "error": None}


# Extract embedded PDF text and use vision transcription for scanned pages.
def pdf_to_text(path: str, vision=call_vision) -> dict:
    import pymupdf

    if not path:
        return {"ok": False, "text": "", "error": "Upload a PDF first."}
    if os.path.getsize(path) >= MAX_UPLOAD_BYTES:
        return {"ok": False, "text": "", "error": "PDF must be smaller than 10 MB. Use a smaller file."}

    try:
        with pymupdf.open(path) as pdf:
            if pdf.needs_pass:
                return {"ok": False, "text": "", "error": "Password-protected PDFs are not supported."}
            if not len(pdf):
                return {"ok": False, "text": "", "error": "The PDF has no pages."}

            page_texts = []
            ocr_pages = 0
            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()
                if not text:
                    ocr_pages += 1
                    if ocr_pages > MAX_PDF_OCR_PAGES:
                        return {
                            "ok": False,
                            "text": "",
                            "error": f"This PDF has more than {MAX_PDF_OCR_PAGES} scanned pages. Split it into smaller PDFs and try again.",
                        }
                    max_dimension = max(page.rect.width, page.rect.height) or 1
                    scale = min(MAX_IMAGE_SIDE / max_dimension, 2)
                    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
                    image_data = base64.b64encode(pixmap.tobytes("png")).decode()
                    try:
                        text = vision(f"data:image/png;base64,{image_data}").strip()
                    except Exception as exc:  # noqa: BLE001
                        return {
                            "ok": False,
                            "text": "",
                            "error": f"PDF vision API error on page {page_number}: {exc}. Check VISION_MODEL in .env.",
                        }
                    if text.upper().startswith("NO_TEXT"):
                        text = ""
                if text:
                    page_texts.append(f"[Page {page_number}]\n{text}")
    except (pymupdf.FileDataError, pymupdf.EmptyFileError, RuntimeError) as exc:
        return {"ok": False, "text": "", "error": f"Could not read this PDF. Make sure it is a valid PDF. Details: {exc}"}

    if not page_texts:
        return {"ok": False, "text": "", "error": "No readable text found in the PDF."}
    return {"ok": True, "text": "\n\n".join(page_texts), "error": None}
