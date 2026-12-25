"""
MarkItDown Dashboard - Local Flask Backend
Run: python app.py  ->  open http://localhost:5000

All video/audio processing runs in background threads and streams
progress via SSE so the browser never times out.
"""

import os
import sys
import re
import inspect
import tempfile
import subprocess
import threading
import json
import time
import secrets
import shutil
import zipfile
import html.parser
import xml.etree.ElementTree as ET
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory, Response, stream_with_context

app = Flask(__name__, static_folder=".", static_url_path="")
APP_ROOT = Path(__file__).resolve().parent

# ── API key store (loaded from .env or set via UI) ────────────────────────────
_api_key            = ""   # Anthropic / Claude
_gemini_api_key     = ""   # Google Gemini
_openrouter_api_key = ""   # OpenRouter (2026-07-24) — nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free

# Vision cascade settings (configurable from UI)
# 2026-07-24: reordered — free Nemotron (via OpenRouter) is now the real
# primary (2 real chart images tested, both correct + fast, ~2-3s), Gemini
# is the reviewer (cheap, catches weak/failed primary output), Claude is a
# last-resort third tier only if both fail — preserves the old quality
# safety net without it being the default cost driver anymore.
_vision_settings = {
    "primary":           "openrouter",  # openrouter | gemini | claude
    "reviewer":          "gemini",      # gemini | claude | none
    "quality_threshold": 40,            # words below this triggers review
    "always_review":     ["price_chart", "diagram"],  # page types always reviewed
    # 2026-07-28: per-provider on/off, independent of whether a key is
    # saved — lets you flip a tier off without deleting/retyping its key.
    # Persisted to .env (VISION_<NAME>_ENABLED) so it survives restarts.
    "enabled": {"local": True, "openrouter": True, "gemini": True, "claude": True},
}

_OPENROUTER_VISION_MODEL = "nvidia/nemotron-3.5-super-vl:free"
# free models are rate limited or down often, so try several
_OPENROUTER_FREE_MODELS = (_OPENROUTER_VISION_MODEL, "google/gemma-4-31b-it:free",
                           "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free")

import local_vision
import second_reading

def _load_env():
    """Load API keys from .env file and environment variables."""
    global _api_key, _gemini_api_key, _openrouter_api_key
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    if os.path.exists(env_path):
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line.startswith("ANTHROPIC_API_KEY"):
                    parts = line.split("=", 1)
                    if len(parts) == 2:
                        key = parts[1].strip().strip('"').strip("'")
                        if key and key != "your-api-key-here":
                            _api_key = key
                if line.startswith("GEMINI_API_KEY"):
                    parts = line.split("=", 1)
                    if len(parts) == 2:
                        key = parts[1].strip().strip('"').strip("'")
                        if key and key != "your-gemini-key-here":
                            _gemini_api_key = key
                if line.startswith("OPENROUTER_API_KEY"):
                    parts = line.split("=", 1)
                    if len(parts) == 2:
                        key = parts[1].strip().strip('"').strip("'")
                        if key and key != "your-openrouter-key-here":
                            _openrouter_api_key = key
                for name, provider in (("VISION_OPENROUTER_ENABLED", "openrouter"),
                                       ("VISION_GEMINI_ENABLED", "gemini"),
                                       ("VISION_CLAUDE_ENABLED", "claude")):
                    if line.startswith(name):
                        parts = line.split("=", 1)
                        if len(parts) == 2:
                            val = parts[1].strip().strip('"').strip("'").lower()
                            if val in ("true", "false"):
                                _vision_settings["enabled"][provider] = (val == "true")
    if not _api_key:
        _api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not _gemini_api_key:
        _gemini_api_key = os.environ.get("GEMINI_API_KEY", "")
    if not _openrouter_api_key:
        _openrouter_api_key = os.environ.get("OPENROUTER_API_KEY", "")

_load_env()
app.config['MAX_CONTENT_LENGTH'] = None   # No upload size limit
app.config['MAX_FORM_PARTS']     = 10000  # Allow large multipart uploads

# ── Config ────────────────────────────────────────────────────────────────────
UPLOAD_FOLDER = tempfile.mkdtemp(prefix="markitdown_")
JOBS_FOLDER = APP_ROOT / ".markitdown_jobs"
JOBS_FOLDER.mkdir(exist_ok=True)


def _optional_timeout_env(name: str):
    value = os.environ.get(name, "").strip()
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    return seconds if seconds > 0 else None


PROCESS_TIMEOUT = _optional_timeout_env("MARKITDOWN_PROCESS_TIMEOUT_SEC")

ALLOWED_EXTENSIONS = {
    ".pdf", ".docx", ".doc", ".pptx", ".ppt",
    ".xlsx", ".xls", ".odt", ".rtf",
    ".html", ".htm", ".csv", ".json", ".xml", ".yaml", ".yml",
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tiff",
    ".zip", ".epub", ".txt", ".md",
    ".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".wma", ".opus",
    ".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".wmv", ".m4v",
}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".wma", ".opus"}
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".wmv", ".m4v"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tiff"}


# ── Dependency checks ─────────────────────────────────────────────────────────
_dep_cache = {}
_dep_lock  = threading.Lock()

def check_markitdown():
    try:
        from markitdown import MarkItDown  # noqa
        return {"installed": True}
    except ImportError:
        return {"installed": False}

def check_whisper():
    try:
        import faster_whisper; return {"available": True, "backend": "faster-whisper"}
    except ImportError: pass
    try:
        import whisper; return {"available": True, "backend": "openai-whisper"}
    except ImportError: pass
    return {"available": False, "backend": None}

def check_ffmpeg():
    with _dep_lock:
        if "ffmpeg" in _dep_cache:
            return _dep_cache["ffmpeg"]
    try:
        r = subprocess.run(["ffmpeg", "-version"], capture_output=True, timeout=5)
        result = r.returncode == 0
    except Exception:
        result = False
    with _dep_lock:
        _dep_cache["ffmpeg"] = result
    return result

def check_ocr():
    try:
        import pytesseract  # noqa
        return {"available": True}
    except ImportError:
        return {"available": False}


def _ocr_image_file(filepath: str) -> tuple[bool, str]:
    """Free local OCR fallback (Tesseract via pytesseract) for image files
    markitdown can't extract text from — no API key required."""
    try:
        import pytesseract
        from PIL import Image
        text = pytesseract.image_to_string(Image.open(filepath)).strip()
        if not text:
            return False, ""
        return True, f"# {Path(filepath).stem}\n\n{text}\n"
    except Exception:
        return False, ""

def check_marker():
    try:
        import marker  # noqa
        return {"available": True}
    except ImportError:
        return {"available": False}

def check_mineru():
    cli = _mineru_cli_path()
    return {"available": bool(cli), "cli": str(cli) if cli else ""}

def _check_ytdlp():
    with _dep_lock:
        if "ytdlp" in _dep_cache:
            return _dep_cache["ytdlp"]
    try:
        r = subprocess.run(
            [sys.executable, "-m", "yt_dlp", "--version"],
            capture_output=True, timeout=10
        )
        result = r.returncode == 0
    except Exception:
        result = False
    with _dep_lock:
        _dep_cache["ytdlp"] = result
    return result

def _warm_dep_cache():
    check_ffmpeg()
    _check_ytdlp()

threading.Thread(target=_warm_dep_cache, daemon=True).start()


# ── MarkItDown factory ────────────────────────────────────────────────────────
def make_markitdown():
    from markitdown import MarkItDown
    try:
        sig    = inspect.signature(MarkItDown.__init__)
        params = set(sig.parameters.keys())
    except Exception:
        params = set()
    return MarkItDown(enable_plugins=False) if "enable_plugins" in params else MarkItDown()


# ── Audio transcription ───────────────────────────────────────────────────────
def transcribe_audio_file(audio_path: str, translate_to_english: bool = False) -> tuple[bool, str]:
    task_label = "English Translation" if translate_to_english else "Transcript"
    try:
        import gpu_whisper
        segments, info = gpu_whisper.transcribe(
            audio_path,
            beam_size=5,
            task="translate" if translate_to_english else "transcribe",
        )
        language = f"{info.language}->en" if translate_to_english else info.language
        lines = [f"# {task_label}\n",
                 f"**Language:** {language}  ",
                 f"**Duration:** {info.duration:.1f}s\n", "---\n"]
        for seg in segments:
            lines.append(f"[{seg.start:.1f}s -> {seg.end:.1f}s] {seg.text.strip()}\n")
        return True, "\n".join(lines)
    except ImportError: pass
    except Exception as e:
        return False, f"faster-whisper failed: {e}"
    try:
        import whisper
        model  = whisper.load_model("base")
        result = model.transcribe(audio_path, task="translate" if translate_to_english else "transcribe")
        text   = result.get("text", "").strip()
        title  = "# English Translation" if translate_to_english else "# Transcript"
        return (True, f"{title}\n\n{text}\n") if text else (False, "Whisper produced no output.")
    except ImportError: pass
    except Exception as e:
        return False, f"whisper failed: {e}"
    return False, "Whisper not installed.\nRun: pip install faster-whisper"


# ── Document conversion (non-AV) ─────────────────────────────────────────────
# ── PDF content-type detection ───────────────────────────────────────────────
def _pdf_is_image_heavy(filepath: str) -> bool:
    """
    Heuristic: if markitdown extracts very little text from a PDF
    relative to its size, it's likely image-heavy (slide deck, scanned doc).
    Returns True = use vision backend.
    """
    try:
        md     = make_markitdown()
        result = md.convert(filepath)
        text   = (result.text_content or "").strip()
        words  = len(text.split())
        size_kb = os.path.getsize(filepath) / 1024
        # Heuristic: fewer than 5 words per KB → image-heavy
        return (size_kb > 50) and (words / max(size_kb, 1) < 5)
    except Exception:
        return False


# ── 3-Tier Page-Aware PDF Pipeline ───────────────────────────────────────────
#
# Tier 1: markitdown — whole PDF, captures text + tables + structure
# Tier 2: Marker   — OCR on image-only pages (extracts text/labels from images)
# Tier 3: Vision   — Claude Vision on pages still empty after Marker
#
# Result: single consolidated Markdown, best content from each tier per page.

def _is_page_empty(text: str) -> bool:
    """
    True if a section has no meaningful body content.
    Catches: blank, image-only, heading-only, picture-omitted, short stubs.
    """
    if not text or not text.strip():
        return True

    # Remove known empty markers from all tools
    cleaned = text
    cleaned = cleaned.replace("<!-- image -->", "")
    cleaned = cleaned.replace("---", "")
    # PyMuPDF4LLM / OpenDataLoader image markers
    import re
    cleaned = re.sub(r'==>.*?<==', '', cleaned)           # "==> picture [...] omitted <=="
    cleaned = re.sub(r'\*\*==>.*?<==\*\*', '', cleaned)   # bold version
    cleaned = cleaned.strip()

    if not cleaned:
        return True

    # Remove heading lines (## Title, # Title, **Title**)
    lines = [l.strip() for l in cleaned.splitlines() if l.strip()]
    non_heading = [
        l for l in lines
        if not l.startswith("#")
        and not (l.startswith("**") and l.endswith("**") and len(l.split()) < 8)
    ]

    # Empty if only headings remain
    if len(non_heading) == 0:
        return True

    # Very short non-heading content (< 8 words total) = likely just a label
    total_words = len(" ".join(non_heading).split())
    if total_words < 8:
        return True

    return False


def _split_pdf_by_page(filepath: str, content: str, total_pages: int) -> list[str]:
    """
    Split PDF markdown output into per-page sections using PyMuPDF.
    Uses actual PDF page text as ground truth — works with any Tier 1 tool.
    Falls back to heading-based split if PyMuPDF unavailable.
    """
    import re

    # Strategy 1: Use PyMuPDF to get per-page text and match to sections
    try:
        import fitz
        doc = fitz.open(filepath)
        page_texts = []
        for page in doc:
            page_texts.append(page.get_text().strip())
        doc.close()

        if page_texts and any(page_texts):
            # Build sections aligned to actual PDF pages
            sections = []
            for i, pt in enumerate(page_texts):
                # Find corresponding content in the Tier 1 output
                # Use first 50 chars of page text as a search key
                key = pt[:60].strip() if pt else ""
                if key and key in content:
                    # Find where this page's content starts in the full output
                    idx = content.find(key)
                    # Find where next page starts
                    next_key = page_texts[i+1][:60].strip() if i+1 < len(page_texts) and page_texts[i+1] else ""
                    if next_key and next_key in content:
                        next_idx = content.find(next_key, idx + 1)
                        if next_idx > idx:
                            sections.append(content[idx:next_idx].strip())
                            continue
                # Fallback: use empty section marker for this page
                sections.append(pt if pt else "")
            if len(sections) >= total_pages * 0.5:
                return sections
    except Exception:
        pass

    # Strategy 2: Split on heading boundaries
    parts = re.split(r'\n(?=#{1,3} )', content)
    if len(parts) >= total_pages * 0.5:
        return parts

    # Strategy 3: Split evenly by estimated chars per page
    if total_pages > 1:
        chunk_size = max(len(content) // total_pages, 100)
        chunks = []
        for i in range(0, len(content), chunk_size):
            chunks.append(content[i:i+chunk_size])
        return chunks

    return [content]


def _get_pdf_page_count(filepath: str) -> int:
    """Get number of pages in PDF."""
    try:
        import fitz
        doc = fitz.open(filepath)
        n = doc.page_count
        doc.close()
        return n
    except Exception:
        try:
            import subprocess as sp
            r = sp.run(
                ["pdfinfo", filepath],
                capture_output=True, text=True, timeout=10
            )
            for line in r.stdout.splitlines():
                if "Pages:" in line:
                    return int(line.split(":")[1].strip())
        except Exception:
            pass
        return 0


def _render_pdf_page_to_image(
    filepath: str,
    page_num: int,
    zoom: float = 1.5,
    jpg_quality: int = 75,
) -> str:
    """Render a single PDF page to base64 JPEG using PyMuPDF.
    Quality=75 reduces image token cost by ~35% vs default 95 with no visible quality loss.
    """
    import base64
    import fitz
    doc  = fitz.open(filepath)
    page = doc[page_num]
    pix     = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    img_b64 = base64.b64encode(pix.tobytes("jpeg", jpg_quality=jpg_quality)).decode()
    doc.close()
    return img_b64


def _ocr_pdf_page(filepath: str, page_num: int, zoom: float = 2.0) -> tuple[bool, str]:
    """Render a PDF page and run local Tesseract OCR — free, no API key,
    used as a Tier-2 fallback before the paid Vision cascade."""
    try:
        import io
        import fitz
        import pytesseract
        from PIL import Image
        doc  = fitz.open(filepath)
        page = doc[page_num]
        pix  = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        img  = Image.open(io.BytesIO(pix.tobytes("png")))
        doc.close()
        text = pytesseract.image_to_string(img, config="--psm 6").strip()
        return bool(text), text
    except Exception:
        return False, ""


def _classify_page_type(img_b64: str) -> str:
    """
    Fast heuristic page type classification using image metadata.
    Returns: 'price_chart' | 'diagram' | 'text_slide' | 'table' | 'unknown'
    We use simple pixel analysis — no API call needed.
    """
    try:
        import base64
        import struct
        # Decode a small portion to check image characteristics
        data = base64.b64decode(img_b64)
        # JPEG images from price chart software tend to be large and complex
        # Simple heuristic: just return 'unknown' — let quality threshold decide
        return "unknown"
    except Exception:
        return "unknown"


def _needs_claude_review(gemini_output: str, page_type: str = "unknown") -> bool:
    """
    Quality gate: decides if Gemini output needs Claude review.
    Returns True if Claude should review this page.
    """
    if not gemini_output or not gemini_output.strip():
        return True

    words = len(gemini_output.split())
    threshold = _vision_settings.get("quality_threshold", 40)

    # Too short — Gemini didn't extract much
    if words < threshold:
        return True

    # Vague filler phrases — Gemini was uncertain
    vague_phrases = [
        "chart showing", "image of", "graph displaying",
        "diagram with", "unable to", "i can see a",
        "the image shows", "this appears to be",
        "screenshot of", "picture of", "photo of"
    ]
    output_lower = gemini_output.lower()
    vague_count = sum(1 for p in vague_phrases if p in output_lower)
    if vague_count >= 2:
        return True

    # Page types that always get Claude review
    always_review = _vision_settings.get("always_review", [])
    if page_type in always_review:
        return True

    return False


def _call_gemini_vision(
    img_b64: str,
    page_num: int,
    gemini_key: str,
    prompt: str = "",
    max_tokens: int = 1024,
) -> str:
    """Call Gemini Flash — cheap primary extraction."""
    import urllib.request as urlreq
    import json as _json

    if not prompt:
        # Optimized prompt: imperative, no hedging, XML-chunked
        # ~45 tokens vs original ~97 tokens (54% reduction)
        prompt = (
            f"<task>Extract page {page_num + 1} content as Markdown.</task>"
            "<rules>Text: exact. Tables: Markdown table. "
            "Price charts: ticker+timeframe+range+key levels+pattern+volume. "
            "Diagrams: labels+arrows+concepts. Output content only.</rules>"
        )

    payload = {
        "contents": [{"parts": [
            {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}},
            {"text": prompt}
        ]}],
        "generationConfig": {"maxOutputTokens": max_tokens, "temperature": 0.1}
    }

    # 2026-07-24: gemini-2.0-flash was deprecated by Google ("no longer
    # available" 404, confirmed live). gemini-flash-lite-latest is a real
    # alias that tracks Google's current lite model rather than a pinned
    # version number, so it won't go stale the same way again. Verified
    # with a real image call before switching, not assumed.
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-lite-latest:generateContent?key={gemini_key}"
    req = urlreq.Request(
        url,
        data=_json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    with urlreq.urlopen(req, timeout=30) as resp:
        data = _json.loads(resp.read())
        candidates = data.get("candidates", [])
        if candidates:
            for part in candidates[0].get("content", {}).get("parts", []):
                if "text" in part:
                    return part["text"].strip()
    return ""


def _call_openrouter_vision(
    img_b64: str,
    page_num: int,
    openrouter_key: str,
    prompt: str = "",
    model: str = _OPENROUTER_VISION_MODEL,
    max_tokens: int = 1024,
) -> str:
    """Call a free vision model via OpenRouter — real primary extraction
    (2026-07-24). Default model (nvidia/nemotron-3-nano-omni-30b-a3b-
    reasoning:free) verified with 2 real chart images before this was
    made the default: correctly identified real tickers, timeframes, and
    specific real annotation text on both, ~2-3s latency, genuinely free.
    """
    import urllib.request as urlreq
    import json as _json

    if not prompt:
        prompt = (
            f"<task>Extract page {page_num + 1} content as Markdown.</task>"
            "<rules>Text: exact. Tables: Markdown table. "
            "Price charts: ticker+timeframe+range+key levels+pattern+volume. "
            "Diagrams: labels+arrows+concepts. Output content only.</rules>"
        )

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
        ]}],
        "max_tokens": max_tokens,
    }
    req = urlreq.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=_json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {openrouter_key}"},
        method="POST",
    )
    with urlreq.urlopen(req, timeout=30) as resp:
        data = _json.loads(resp.read())
        choices = data.get("choices") or []
        if choices:
            content = (choices[0].get("message") or {}).get("content")
            if content:
                return content.strip()
    return ""


def _call_claude_vision(
    img_b64: str,
    page_num: int,
    claude_key: str,
    gemini_draft: str = "",
    prompt: str = "",
    model: str = "",
    max_tokens: int = 0,
) -> str:
    """
    Claude vision — quality reviewer.
    With gemini_draft: uses Haiku (correction task, cheap).
    Without gemini_draft: uses Sonnet (cold extraction, quality matters).
    """
    import urllib.request as urlreq
    import json as _json

    if prompt:
        model = model or "claude-haiku-4-5"
        max_tokens = max_tokens or 1200
    elif gemini_draft:
        # Correction task — Haiku is sufficient and 10x cheaper
        # Truncate draft to 300 tokens max to avoid bloating input
        draft_truncated = gemini_draft[:1200] + ("..." if len(gemini_draft) > 1200 else "")
        prompt = (
            f"<task>Improve this page {page_num + 1} extraction — it is incomplete or vague.</task>"
            f"<draft>{draft_truncated}</draft>"
            "<fix>Add: ticker+timeframe+price range+key levels+pattern+volume for charts. "
            "All labels+arrows for diagrams. Fix errors. Output corrected Markdown only.</fix>"
        )
        model      = model or "claude-haiku-4-5"
        max_tokens = max_tokens or 800   # correction, not full generation
    else:
        # Cold extraction — Sonnet for quality
        prompt = (
            f"<task>Extract page {page_num + 1} as Markdown.</task>"
            "<rules>Text: exact. Tables: Markdown. "
            "Charts: ticker+timeframe+range+levels+pattern+volume. "
            "Diagrams: all labels+structure. Output content only.</rules>"
        )
        model      = model or "claude-sonnet-4-6"
        max_tokens = max_tokens or 1024

    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": [
            {"type": "image", "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": img_b64
            }},
            {"type": "text", "text": prompt}
        ]}]
    }
    req = urlreq.Request(
        "https://api.anthropic.com/v1/messages",
        data=_json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
            "x-api-key": claude_key
        },
        method="POST"
    )
    with urlreq.urlopen(req, timeout=60) as resp:
        data = _json.loads(resp.read())
        for block in data.get("content", []):
            if block.get("type") == "text":
                return block["text"].strip()
    return ""


def _vision_describe_page(
    img_b64: str,
    page_num: int,
    api_key: str,
    gemini_key: str = "",
    page_type: str = "unknown",
    openrouter_key: str = "",
    prompt: str = "",
) -> tuple[str, str]:
    """
    Cascade vision (reordered 2026-07-24): free OpenRouter/Nemotron primary
    -> quality check -> Gemini review if weak or if the primary call itself
    failed (rate limit/timeout on the free tier is a real risk under bulk
    load, not just weak output) -> Claude as a last-resort third tier,
    only if both of the above come back empty. Preserves the old Claude
    safety net without it being the default cost driver.
    Returns (description, source) — source is one of 'openrouter',
    'gemini', 'openrouter+gemini', 'claude', or a '+claude' combo.
    """
    reviewer = _vision_settings.get("reviewer", "gemini")
    primary  = _vision_settings.get("primary", "openrouter")
    enabled  = _vision_settings.get("enabled", {})

    primary_out = ""
    primary_source = ""

    # ── Path 0: this machine's GPU ──
    if enabled.get("local", True) and local_vision.available():
        try:
            primary_out = local_vision.describe(img_b64, prompt or f"Extract page {page_num + 1} as Markdown. Visible evidence only.")
            primary_source = "local"
            if primary_out and not _needs_claude_review(primary_out, page_type):
                return primary_out, "local"
        except Exception:
            pass

    # ── Path 1: OpenRouter/Nemotron primary (free) ──
    if openrouter_key and primary == "openrouter" and enabled.get("openrouter", True):
        for free_model in _OPENROUTER_FREE_MODELS:
            try:
                out = _call_openrouter_vision(img_b64, page_num, openrouter_key, prompt=prompt, model=free_model)
            except Exception:
                continue              # rate limited or down: next free model
            if out:
                if not _needs_claude_review(out, page_type):
                    return out, "openrouter"
                primary_out, primary_source = out, "openrouter"
                break

    # ── Path 2: Gemini reviewer (cheap) — reviews weak/failed primary ──
    if gemini_key and reviewer == "gemini" and enabled.get("gemini", True):
        try:
            gemini_out = _call_gemini_vision(img_b64, page_num, gemini_key, prompt=prompt)
            if gemini_out:
                source = f"{primary_source}+gemini" if primary_source else "gemini"
                return gemini_out, source
        except Exception:
            pass
        if primary_out:
            return primary_out, primary_source or "openrouter"

    # ── Path 3: Claude — last resort, only if both above failed/empty ──
    if api_key and enabled.get("claude", True):
        try:
            claude_out = _call_claude_vision(img_b64, page_num, api_key,
                                              gemini_draft=primary_out, prompt=prompt)
            if claude_out:
                source = f"{primary_source}+claude" if primary_source else "claude"
                return claude_out, source
        except Exception:
            pass

    if primary_out:
        return primary_out, primary_source or "openrouter"
    return "", "none"


def _marker_ocr_pages(filepath: str, page_indices: list[int]) -> dict[int, str]:
    """
    Run Marker OCR on specific pages of a PDF.
    Returns dict of {page_index: text}.
    """
    results = {}
    try:
        from marker.converters.pdf import PdfConverter
        from marker.models import create_model_dict
        from marker.output import text_from_rendered
        import fitz

        # Extract specific pages into a temp PDF
        src_doc = fitz.open(filepath)
        for page_idx in page_indices:
            try:
                tmp_doc = fitz.open()
                tmp_doc.insert_pdf(src_doc, from_page=page_idx, to_page=page_idx)
                tmp_path = filepath + f"_p{page_idx}.pdf"
                tmp_doc.save(tmp_path)
                tmp_doc.close()

                converter = PdfConverter(artifact_dict=create_model_dict())
                rendered  = converter(tmp_path)
                text, _, _ = text_from_rendered(rendered)
                results[page_idx] = text.strip() if text else ""
                try: os.remove(tmp_path)
                except: pass
            except Exception:
                results[page_idx] = ""
        src_doc.close()
    except ImportError:
        pass
    except Exception:
        pass
    return results


def _convert_pdf_3tier_legacy_shadowed(
    filepath: str,
    api_key: str = "",
    gemini_key: str = "",
    progress_cb=None
) -> tuple[bool, str]:
    """
    Legacy implementation kept private after the selectable CPU-first
    convert_pdf_3tier() below became the active router target.

    3-tier page-aware PDF pipeline:
    Tier 1: markitdown → whole PDF, captures text/tables
    Tier 2: Marker   → OCR on image-only pages
    Tier 3: Vision   → Claude Vision on still-empty pages (only if api_key set)
    Returns consolidated single Markdown.
    """
    def p(msg):
        if progress_cb: progress_cb(msg)

    has_pymupdf = False
    try:
        import fitz
        has_pymupdf = True
    except ImportError:
        pass

    # ── Tier 1: Fast text extraction (markitdown + pypdfium) ─────────────────
    # We use markitdown for instant text extraction — no AI models needed.
    # Image-only pages are detected and sent to Gemini/Claude in Tier 3.
    p("Tier 1: Fast text extraction (markitdown)...")
    text_ok = False
    text_content = ""
    page_contents = {}

    # Use markitdown for fast full-doc extraction
    ok1, content1 = _convert_with_markitdown(filepath)
    if ok1 and content1.strip():
        text_content = content1
        text_ok = True
        p(f"  Text extraction OK — {len(content1.split())} words extracted")
    else:
        p("  markitdown extraction failed — will use Vision for all pages")

    # If text extraction produced full content without page split, work with it.
    if text_ok and not page_contents:
        page_count = _get_pdf_page_count(filepath)

        # Find empty sections in the text output.
        sections = _split_pdf_by_page(filepath, text_content, max(page_count, 1))
        empty_sections = [i for i, s in enumerate(sections) if _is_page_empty(s)]

        p(f"  markitdown: {len(sections)} sections, {len(empty_sections)} image-only gaps")

        if not empty_sections:
            p("  All content captured by markitdown.")
            return True, text_content

        # ── Tier 2: Marker on empty sections ─────────────────────────────────
        tier2_results = {}
        if check_marker()["available"] and has_pymupdf:
            p(f"Tier 2: Running Marker OCR on {len(empty_sections)} image-only pages...")
            # Map section indices back to approximate PDF page numbers
            page_ratio = max(page_count, 1) / max(len(sections), 1)
            page_indices = [int(i * page_ratio) for i in empty_sections]
            page_indices = [min(p_idx, page_count - 1) for p_idx in page_indices]
            tier2_results = _marker_ocr_pages(filepath, page_indices)
            still_empty = [empty_sections[i] for i, p_idx in enumerate(page_indices)
                          if not tier2_results.get(p_idx, "").strip()]
            p(f"  Marker: filled {len(empty_sections) - len(still_empty)} gaps, {len(still_empty)} remain")
        else:
            still_empty = empty_sections
            if not check_marker()["available"]:
                p("  Tier 2 skipped (Marker not installed)")

        # Fill Marker results into sections
        for i, sec_idx in enumerate(empty_sections):
            page_ratio = max(page_count, 1) / max(len(sections), 1)
            p_idx = int(sec_idx * page_ratio)
            p_idx = min(p_idx, page_count - 1)
            marker_text = tier2_results.get(p_idx, "").strip()
            if marker_text:
                sections[sec_idx] = marker_text

        # ── Tier 3: Claude Vision on still-empty sections ─────────────────────
        if still_empty and (api_key or gemini_key) and has_pymupdf:
            p(f"Tier 3: Vision cascade on {len(still_empty)} remaining image pages...")
            gemini_count = claude_count = gemini_claude_count = 0
            for sec_idx in still_empty:
                page_ratio = max(page_count, 1) / max(len(sections), 1)
                p_idx = int(sec_idx * page_ratio)
                p_idx = min(p_idx, page_count - 1)
                try:
                    img_b64 = _render_pdf_page_to_image(filepath, p_idx)
                    desc, source = _vision_describe_page(
                        img_b64, p_idx, api_key, gemini_key, openrouter_key=_openrouter_api_key
                    )
                    if desc:
                        icon = {"gemini": "⚡", "claude": "🤖", "gemini+claude": "⚡🤖"}.get(source, "👁")
                        sections[sec_idx] = f"> {icon} *{source} analysis:*\n\n{desc}"
                        if source == "gemini": gemini_count += 1
                        elif source == "claude": claude_count += 1
                        elif source == "gemini+claude": gemini_claude_count += 1
                except Exception as ve:
                    p(f"  Vision failed for page {p_idx}: {ve}")
            p(f"  Vision done: {gemini_count} Gemini, {claude_count} Claude, {gemini_claude_count} Gemini+Claude reviewed")
        elif still_empty and not api_key:
            p(f"  Tier 3 skipped (no API key) — {len(still_empty)} diagram pages left as placeholders")
        elif still_empty and not has_pymupdf:
            p("  Tier 3 skipped (PyMuPDF not installed: pip install pymupdf)")

        # ── Consolidate ───────────────────────────────────────────────────────
        final = "\n\n---\n\n".join(s for s in sections if s.strip())
        tier_summary = (
            f"\n\n---\n\n> **Conversion summary:** "
            f"markitdown text ({len(sections) - len(empty_sections)} sections) + "
            f"Gemini/Claude Vision ({len(empty_sections)} image pages)"
        )
        return True, final + tier_summary

    elif text_ok and page_contents:
        # Page-level text extraction succeeded
        all_pages = sorted(page_contents.keys())
        empty_pages = [pg for pg in all_pages if _is_page_empty(page_contents[pg])]
        p(f"  markitdown: {len(all_pages)} pages, {len(empty_pages)} image-only")

        # Tier 2 + 3 on empty pages
        if empty_pages and check_marker()["available"] and has_pymupdf:
            p(f"Tier 2: Marker OCR on {len(empty_pages)} pages...")
            t2 = _marker_ocr_pages(filepath, empty_pages)
            for pg, text in t2.items():
                if text.strip():
                    page_contents[pg] = text

        still_empty = [pg for pg in empty_pages if _is_page_empty(page_contents[pg])]
        if still_empty and (api_key or gemini_key) and has_pymupdf:
            p(f"Tier 3: Vision cascade on {len(still_empty)} pages...")
            for pg in still_empty:
                try:
                    img_b64 = _render_pdf_page_to_image(filepath, pg)
                    desc, source = _vision_describe_page(img_b64, pg, api_key, gemini_key, openrouter_key=_openrouter_api_key)
                    if desc:
                        icon = {"gemini": "⚡", "claude": "🤖", "gemini+claude": "⚡🤖"}.get(source, "👁")
                        page_contents[pg] = f"> {icon} *{source} analysis:*\n\n{desc}"
                except Exception:
                    pass

        final = "\n\n---\n\n".join(
            page_contents[pg] for pg in sorted(page_contents.keys())
            if page_contents[pg].strip()
        )
        return True, final

    # Text extraction failed entirely — fall back to markitdown.
    p("Text extraction failed, falling back to markitdown...")
    return _convert_with_markitdown(filepath)


# ── Smart document conversion router ─────────────────────────────────────────
def convert_document(filepath: str, backend: str = "auto", api_key: str = "", progress_cb=None) -> tuple[bool, str]:
    """
    Smart conversion router:
    auto / 3tier-pymupdf   → pymupdf4llm → Gemini → Claude (default, fast CPU)
    3tier-opendataloader   → OpenDataLoader → Gemini → Claude (benchmark)
    3tier-mineru           → MinerU local pipeline → Gemini → Claude
    3tier-local-consensus  → PyMuPDF + OpenDataLoader + MinerU → Gemini → Claude
    model-book             → local chart geometry + selective Gemini/Claude
    markitdown             → markitdown only (text PDFs)
    marker                 → Marker OCR only
    vision                 → Claude Vision per-page only
    """
    ext = Path(filepath).suffix.lower()

    def p(msg):
        if progress_cb:
            progress_cb(msg)

    # Non-PDF: expose a simple engine choice instead of hiding the path.
    if ext != ".pdf":
        if backend == "text-only":
            p("Converting with text-only extractor...")
            ok, content = _convert_with_text_only(filepath)
            p(f"Text-only extractor found {len(content.split())} words." if ok else "Text-only extraction failed.")
            return ok, content
        ok, content = _convert_with_markitdown(filepath)
        p(f"MarkItDown extracted {len(content.split())} words." if ok else "MarkItDown conversion failed.")
        if ok or backend == "markitdown":
            return ok, content
        if ext in IMAGE_EXTS and check_ocr()["available"]:
            p("Trying local OCR (Tesseract)...")
            ok_ocr, content_ocr = _ocr_image_file(filepath)
            if ok_ocr:
                p(f"Tesseract OCR found {len(content_ocr.split())} words.")
                return True, content_ocr
            p("Tesseract OCR found no text.")
        p("Trying text-only fallback...")
        ok2, content2 = _convert_with_text_only(filepath)
        p(f"Text-only fallback found {len(content2.split())} words." if ok2 else "Text-only fallback failed.")
        return (ok2, content2) if ok2 else (ok, content)

    # PDF routing
    if backend == "markitdown":
        p("Converting PDF with MarkItDown only...")
        ok, content = _convert_with_markitdown(filepath)
        p(f"MarkItDown extracted {len(content.split())} words." if ok else "MarkItDown conversion failed.")
        return ok, content
    if backend == "marker":
        return convert_with_marker(filepath, progress_cb=progress_cb)
    if backend == "vision":
        return convert_pdf_with_vision(filepath, api_key, progress_cb=progress_cb)
    if backend == "3tier-opendataloader":
        return convert_pdf_3tier(
            filepath, api_key=api_key,
            gemini_key=_gemini_api_key, tier1="opendataloader",
            progress_cb=progress_cb
        )
    if backend == "3tier-mineru":
        return convert_pdf_3tier(
            filepath, api_key=api_key,
            gemini_key=_gemini_api_key, tier1="mineru",
            progress_cb=progress_cb
        )
    if backend == "3tier-local-consensus":
        return convert_pdf_local_consensus(
            filepath, api_key=api_key, gemini_key=_gemini_api_key,
            progress_cb=progress_cb
        )
    if backend == "model-book":
        return convert_pdf_model_book(
            filepath, api_key=api_key, gemini_key=_gemini_api_key,
            progress_cb=progress_cb
        )
    # Default: auto / 3tier-pymupdf
    return convert_pdf_3tier(
        filepath, api_key=api_key,
        gemini_key=_gemini_api_key, tier1="pymupdf4llm",
        progress_cb=progress_cb
    )


# ── pymupdf4llm backend ───────────────────────────────────────────────────────
def convert_with_pymupdf4llm(filepath: str) -> tuple[bool, str]:
    """CPU-only, no AI models, instant. Best for native PDFs."""
    try:
        import pymupdf4llm
        content = pymupdf4llm.to_markdown(filepath)
        return (True, content) if content and content.strip() \
            else (False, "pymupdf4llm produced no output.")
    except ImportError:
        return False, "pymupdf4llm not installed. Run: pip install pymupdf4llm"
    except Exception as e:
        return False, f"pymupdf4llm error: {e}"


# ── OpenDataLoader backend ────────────────────────────────────────────────────
def convert_with_opendataloader(filepath: str) -> tuple[bool, str]:
    """Rule-based, CPU-only PDF conversion via opendataloader-pdf."""
    try:
        import opendataloader_pdf
        out_dir = tempfile.mkdtemp(prefix="opendataloader_", dir=UPLOAD_FOLDER)
        try:
            opendataloader_pdf.convert(filepath, output_dir=out_dir, format="markdown", quiet=True)
            md_files = sorted(Path(out_dir).rglob("*.md"), key=lambda p: p.stat().st_size, reverse=True)
            if not md_files:
                return False, "OpenDataLoader produced no Markdown output."
            content = md_files[0].read_text(encoding="utf-8", errors="replace").strip()
            return (True, content) if content else (False, "OpenDataLoader Markdown output was empty.")
        finally:
            shutil.rmtree(out_dir, ignore_errors=True)
    except ImportError:
        try:
            from opendataloader import PDFLoader
            content = PDFLoader(filepath).to_markdown()
            return (True, content) if content and content.strip() \
                else (False, "OpenDataLoader produced no output.")
        except Exception:
            pass
        return False, "OpenDataLoader not installed. Run: pip install opendataloader-pdf"
    except Exception as e:
        return False, f"OpenDataLoader error: {e}"


def convert_with_marker(filepath: str, progress_cb=None) -> tuple[bool, str]:
    """Direct Marker OCR backend for PDFs."""
    def p(msg):
        if progress_cb:
            progress_cb(msg)

    if not check_marker()["available"]:
        return False, "Marker not installed. Run: .\\.venv\\Scripts\\python.exe -m pip install marker-pdf"
    try:
        page_count = _get_pdf_page_count(filepath)
        if page_count <= 0:
            return False, "Could not detect PDF page count for Marker."
        p(f"Marker: OCR/layout extraction on {page_count} pages...")
        results = _marker_ocr_pages(filepath, list(range(page_count)))
        pages = []
        for idx in range(page_count):
            text = (results.get(idx) or "").strip()
            if text:
                pages.append(f"## Page {idx + 1}\n\n{text}")
        if not pages:
            return False, "Marker produced no Markdown output."
        content = "\n\n---\n\n".join(pages)
        p(f"Marker extracted {len(content.split())} words from {len(pages)} pages.")
        return True, content
    except Exception as e:
        return False, f"Marker error: {e}"


def convert_pdf_with_vision(filepath: str, api_key: str = "", progress_cb=None) -> tuple[bool, str]:
    """Direct vision backend: render each page and describe it with Gemini/Claude."""
    def p(msg):
        if progress_cb:
            progress_cb(msg)

    if not (api_key or _gemini_api_key):
        return False, "No Vision key set. Add Gemini or Claude key in Settings."
    try:
        import fitz  # noqa
    except ImportError:
        return False, "PyMuPDF not installed. Run: .\\.venv\\Scripts\\python.exe -m pip install pymupdf"

    page_count = _get_pdf_page_count(filepath)
    if page_count <= 0:
        return False, "Could not detect PDF page count for Vision."

    pages = []
    p(f"Vision: rendering and describing {page_count} pages...")
    for page_idx in range(page_count):
        p(f"Vision: page {page_idx + 1} of {page_count}...")
        try:
            img_b64 = _render_pdf_page_to_image(filepath, page_idx)
            desc, source = _vision_describe_page(img_b64, page_idx, api_key, _gemini_api_key, openrouter_key=_openrouter_api_key)
            if desc:
                pages.append(f"## Page {page_idx + 1}\n\n> *{source} analysis:*\n\n{desc}")
            else:
                pages.append(f"## Page {page_idx + 1}\n\n> Vision produced no description.")
        except Exception as e:
            pages.append(f"## Page {page_idx + 1}\n\n> Vision failed: {e}")

    content = "\n\n---\n\n".join(pages).strip()
    if content:
        p(f"Vision completed {page_count} pages.")
        return True, content
    return False, "Vision produced no Markdown output."


def _mineru_cli_path():
    local_cli = Path(sys.executable).parent / ("mineru.exe" if os.name == "nt" else "mineru")
    if local_cli.exists():
        return local_cli
    found = shutil.which("mineru")
    return Path(found) if found else None


def convert_with_mineru(filepath: str) -> tuple[bool, str]:
    """Local CPU-friendly MinerU pipeline backend. Optional dependency."""
    cli = _mineru_cli_path()
    if not cli:
        return False, "MinerU not installed. Run: .\\.venv\\Scripts\\python.exe -m pip install \"mineru[all]\""

    out_dir = tempfile.mkdtemp(prefix="mineru_parse_", dir=UPLOAD_FOLDER)
    try:
        r = subprocess.run(
            [str(cli), "-p", filepath, "-o", out_dir, "-b", "pipeline"],
            capture_output=True, text=True, timeout=PROCESS_TIMEOUT
        )
        if r.returncode != 0:
            err = (r.stderr or r.stdout or "MinerU failed.").strip()
            return False, err.splitlines()[-1] if err else "MinerU failed."

        md_files = sorted(
            Path(out_dir).rglob("*.md"),
            key=lambda p: p.stat().st_size,
            reverse=True,
        )
        if not md_files:
            return False, "MinerU produced no Markdown output."

        content = md_files[0].read_text(encoding="utf-8", errors="replace").strip()
        return (True, content) if content else (False, "MinerU Markdown output was empty.")
    except Exception as e:
        return False, f"MinerU error: {e}"
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


def convert_pdf_local_consensus(
    filepath: str,
    api_key: str = "",
    gemini_key: str = "",
    progress_cb=None,
) -> tuple[bool, str]:
    """Run all local PDF parsers first; send only still-empty pages to Vision."""
    def p(msg):
        if progress_cb:
            progress_cb(msg)

    try:
        import fitz  # noqa
        has_pymupdf = True
    except ImportError:
        has_pymupdf = False

    page_count = _get_pdf_page_count(filepath)
    local_runs = []

    extractors = [
        ("PyMuPDF4LLM", convert_with_pymupdf4llm, True),
        ("OpenDataLoader", convert_with_opendataloader, True),
        ("MinerU", convert_with_mineru, bool(_mineru_cli_path())),
    ]
    for label, fn, enabled in extractors:
        if not enabled:
            p(f"{label}: skipped (not installed).")
            continue
        p(f"{label}: local extraction...")
        ok, content = fn(filepath)
        if ok and content.strip():
            p(f"{label}: {len(content.split())} words extracted.")
            local_runs.append((label, content))
        else:
            p(f"{label}: {content}")

    if not local_runs:
        return False, "All local PDF extractors failed."

    if page_count <= 0:
        label, content = max(local_runs, key=lambda item: len(item[1].split()))
        return True, content + f"\n\n---\n\n> **Pipeline:** Local consensus fallback, best output from {label}."

    p(f"Consensus: comparing {len(local_runs)} local outputs across {page_count} pages...")
    page_candidates = [[] for _ in range(page_count)]
    for label, content in local_runs:
        sections = _split_pdf_by_page(filepath, content, max(page_count, 1))
        if len(sections) < page_count:
            sections = sections + [""] * (page_count - len(sections))
        for idx in range(page_count):
            text = (sections[idx] if idx < len(sections) else "").strip()
            if text and not _is_page_empty(text):
                page_candidates[idx].append((label, text, len(text.split())))

    sections = []
    local_source_counts = {}
    empty_pages = []
    for idx, candidates in enumerate(page_candidates):
        if candidates:
            label, text, _ = max(candidates, key=lambda item: item[2])
            local_source_counts[label] = local_source_counts.get(label, 0) + 1
            sections.append(text)
        else:
            sections.append("")
            empty_pages.append(idx)

    p(f"Consensus: local tools filled {page_count - len(empty_pages)} of {page_count} pages.")
    if empty_pages and (api_key or gemini_key) and has_pymupdf:
        p(f"Tier 3: Vision only for {len(empty_pages)} unresolved pages...")
        for p_idx in empty_pages:
            try:
                img_b64 = _render_pdf_page_to_image(filepath, p_idx)
                desc, source = _vision_describe_page(img_b64, p_idx, api_key, gemini_key, openrouter_key=_openrouter_api_key)
                if desc:
                    sections[p_idx] = f"> *{source}:*\n\n{desc}"
            except Exception as ve:
                p(f"  Vision failed page {p_idx + 1}: {ve}")
    elif empty_pages:
        p(f"Vision skipped; {len(empty_pages)} pages remain local-only placeholders.")

    final_sections = []
    for idx, text in enumerate(sections):
        if text.strip():
            final_sections.append(f"## Page {idx + 1}\n\n{text.strip()}")
        else:
            final_sections.append(f"## Page {idx + 1}\n\n> No local text extracted for this page.")

    summary_bits = ", ".join(f"{k}: {v} pages" for k, v in sorted(local_source_counts.items()))
    cloud_pages = len([s for i, s in enumerate(sections) if i in empty_pages and s.strip()])
    summary = (
        "\n\n---\n\n> **Pipeline:** PyMuPDF4LLM + OpenDataLoader + MinerU local consensus"
        f"; local sources: {summary_bits or 'none'}; cloud vision pages: {cloud_pages}."
    )
    return True, "\n\n---\n\n".join(final_sections) + summary


def _model_book_output_root(filepath: str) -> Path:
    path = Path(filepath).resolve()
    for parent in path.parents:
        if parent.parent == JOBS_FOLDER:
            return parent
    return path.parent


def _model_book_image_ref(root: Path, img_path: Path) -> str:
    rel = img_path.relative_to(root).as_posix()
    if root.parent == JOBS_FOLDER:
        return f"/api/job-asset/{root.name}/{rel}"
    return rel


def _md_cell(value) -> str:
    return str(value or "").replace("|", "\\|").replace("\n", " ").strip()


def _rect_tuple(rect) -> tuple[float, float, float, float]:
    return tuple(round(float(v), 1) for v in rect)


def _page_text_lines(page, limit: int = 80) -> list[dict]:
    lines = {}
    for x0, y0, x1, y1, word, block, line, word_no in page.get_text("words"):
        key = (block, line)
        lines.setdefault(key, []).append((x0, y0, x1, y1, word_no, word))

    out = []
    for vals in lines.values():
        vals = sorted(vals, key=lambda item: item[4])
        text = " ".join(v[5] for v in vals).strip()
        if not text:
            continue
        out.append({
            "bbox": (
                round(min(v[0] for v in vals), 1),
                round(min(v[1] for v in vals), 1),
                round(max(v[2] for v in vals), 1),
                round(max(v[3] for v in vals), 1),
            ),
            "text": text,
        })
    return sorted(out, key=lambda item: (item["bbox"][1], item["bbox"][0]))[:limit]


def _page_image_summary(page) -> tuple[list[dict], float]:
    page_area = max(float(page.rect.width * page.rect.height), 1.0)
    infos = []
    for info in page.get_image_info(xrefs=True):
        bbox = tuple(float(v) for v in info.get("bbox", (0, 0, 0, 0)))
        area = max((bbox[2] - bbox[0]) * (bbox[3] - bbox[1]), 0)
        infos.append({
            "bbox": _rect_tuple(bbox),
            "width": info.get("width", 0),
            "height": info.get("height", 0),
            "area_ratio": round(area / page_area, 3),
        })
    infos.sort(key=lambda item: item["area_ratio"], reverse=True)
    return infos, (infos[0]["area_ratio"] if infos else 0.0)


def _is_model_book_chart_page(text: str, image_ratio: float, drawing_count: int, page_rect) -> bool:
    upper = (text or "").upper()
    terms = [
        "PIVOT", "BASE", "BREAKOUT", "BREAKS", "REVERSAL", "RECLAIM",
        "VOLUME", "WICK", "CLOSE", "RANGE", "GAP", "TIGHT", "EMA", "SMA",
    ]
    term_hits = sum(1 for term in terms if term in upper)
    has_timeframe = bool(re.search(r"\b(1D|1W|DAILY|WEEKLY)\b", upper))
    wide_chart = page_rect.width > page_rect.height and page_rect.width >= 1000
    sparse_text = len((text or "").split()) <= 260
    return (
        image_ratio >= 0.35
        and (drawing_count >= 4 or term_hits >= 1 or has_timeframe or sparse_text)
    ) or (wide_chart and image_ratio >= 0.25 and term_hits >= 2)


def _model_book_page_zoom(page_rect) -> float:
    return 1.0 if max(page_rect.width, page_rect.height) >= 1600 else 2.0


def _save_model_book_page_image(doc, page_idx: int, asset_dir: Path) -> Path:
    import fitz

    page = doc[page_idx]
    zoom = _model_book_page_zoom(page.rect)
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    out = asset_dir / f"page_{page_idx + 1:04d}.jpg"
    pix.save(str(out), jpg_quality=88)
    return out


def _model_book_prompt(page_num: int, local_text: str, gemini_draft: str = "") -> str:
    draft = f"<draft>{gemini_draft[:1800]}</draft>" if gemini_draft else ""
    local = (local_text or "")[:1800]
    return (
        f"<task>Extract annotated trading model-book chart page {page_num + 1}.</task>"
        f"<local_ocr>{local}</local_ocr>{draft}"
        "<rules>Use visible evidence only. Preserve exact annotation text. "
        "State unknown when close/wick/zone, exact date, or exact price cannot be proven. "
        "Output compact Markdown with: Chart identity; timeframe daily/weekly/intraday; "
        "annotation map with each label and arrow/line target; base boundaries; "
        "pivot type close/wick/zone/unknown; contraction sequence; close location; "
        "volume relationship; uncertainty notes.</rules>"
    )


def _needs_model_book_review(text: str) -> bool:
    if not text or len(text.split()) < 90:
        return True
    lower = text.lower()
    vague = ["unable to", "not visible", "appears to be", "chart showing", "image of"]
    if sum(1 for item in vague if item in lower) >= 2:
        return True
    required = ["timeframe", "annotation", "volume"]
    return any(item not in lower for item in required)


def _model_book_vision_page(
    filepath: str,
    page_idx: int,
    local_text: str,
    api_key: str,
    gemini_key: str,
    page_rect,
    openrouter_key: str = "",
) -> tuple[str, str]:
    """Reordered 2026-07-24: free OpenRouter/Nemotron primary, Gemini
    reviewer (also the fallback if the free primary call itself fails —
    real risk on a free tier under bulk load, not just weak output),
    Claude last-resort third tier. Same reasoning as _vision_describe_page()."""
    zoom = _model_book_page_zoom(page_rect)
    img_b64 = _render_pdf_page_to_image(filepath, page_idx, zoom=zoom, jpg_quality=88)
    prompt = _model_book_prompt(page_idx, local_text)

    enabled = _vision_settings.get("enabled", {})

    if enabled.get("local", True) and local_vision.available():
        try:
            local_out = local_vision.describe(img_b64, prompt)
            if local_out and not _needs_model_book_review(local_out):
                return local_out, "local"
        except Exception:
            pass

    primary_out = ""
    primary_source = ""
    if openrouter_key and enabled.get("openrouter", True):
        try:
            primary_out = _call_openrouter_vision(img_b64, page_idx, openrouter_key, prompt=prompt, max_tokens=1800)
            if primary_out and (not gemini_key or not _needs_model_book_review(primary_out)):
                return primary_out, "openrouter"
            primary_source = "openrouter"
        except Exception:
            pass

    gemini_out = ""
    if gemini_key and enabled.get("gemini", True):
        gemini_out = _call_gemini_vision(
            img_b64, page_idx, gemini_key,
            prompt=_model_book_prompt(page_idx, local_text, primary_out),
            max_tokens=1800,
        )
        if gemini_out and (not api_key or not _needs_model_book_review(gemini_out)):
            source = f"{primary_source}+gemini" if primary_source else "gemini"
            return gemini_out, source

    best_so_far = gemini_out or primary_out
    if api_key and enabled.get("claude", True) and not best_so_far:
        claude_prompt = _model_book_prompt(page_idx, local_text, gemini_out or primary_out)
        claude_out = _call_claude_vision(
            img_b64, page_idx, api_key,
            gemini_draft=gemini_out or primary_out,
            prompt=claude_prompt,
            model="claude-haiku-4-5",
            max_tokens=1800,
        )
        if claude_out:
            source = "+".join(s for s in (primary_source, "gemini" if gemini_out else "", "claude") if s)
            return claude_out, source

    if best_so_far:
        source = f"{primary_source}+gemini" if (primary_source and gemini_out) else (primary_source or "gemini")
        return best_so_far, source
    return "", ""


def convert_pdf_model_book(
    filepath: str,
    api_key: str = "",
    gemini_key: str = "",
    progress_cb=None,
) -> tuple[bool, str]:
    """Model-book mode: local chart geometry first, API only for chart-like pages."""
    def p(msg):
        if progress_cb:
            progress_cb(msg)

    try:
        import fitz  # noqa
    except ImportError:
        return False, "PyMuPDF not installed. Run: .\\.venv\\Scripts\\python.exe -m pip install pymupdf"

    p("Model Book: local PDF geometry scan...")
    doc = fitz.open(filepath)
    page_count = doc.page_count
    root = _model_book_output_root(filepath)
    asset_dir = root / "model_book_assets"
    asset_dir.mkdir(parents=True, exist_ok=True)

    p("Model Book: local text extraction...")
    ok, content = convert_with_pymupdf4llm(filepath)
    if not ok:
        ok, content = _convert_with_markitdown(filepath)
    sections = _split_pdf_by_page(filepath, content if ok else "", max(page_count, 1))

    header = (
        "# Model Book Chart Extraction\n\n"
        "> Local-first pipeline: PyMuPDF text, image boxes, drawing counts, "
        "and page assets on every chart-like page; Gemini/Claude only for chart-like pages when keys are set."
    )
    pages = [header]
    chart_pages = vision_pages = local_only_charts = 0

    for idx, page in enumerate(doc):
        if idx and idx % 25 == 0:
            p(f"Model Book: processed {idx}/{page_count} pages...")

        local_text = page.get_text("text").strip()
        section_text = (sections[idx] if idx < len(sections) else "").strip()
        lines = _page_text_lines(page)
        images, image_ratio = _page_image_summary(page)
        drawing_count = len(page.get_drawings())
        is_chart = _is_model_book_chart_page(local_text, image_ratio, drawing_count, page.rect)

        page_md = [f"## Page {idx + 1}", ""]
        page_md.append(f"**Page type:** {'model-book chart' if is_chart else 'text/document'}")
        page_md.append(f"**Page size:** `{_rect_tuple(page.rect)}`")
        page_md.append(f"**Images:** `{len(images)}`; **largest image area:** `{image_ratio}`; **drawings:** `{drawing_count}`")

        if images:
            page_md.append(f"**Largest image bbox:** `{images[0]['bbox']}`; **source pixels:** `{images[0]['width']}x{images[0]['height']}`")

        if is_chart:
            chart_pages += 1
            img_path = _save_model_book_page_image(doc, idx, asset_dir)
            img_ref = _model_book_image_ref(root, img_path)
            page_md.extend([
                "",
                f"![Page {idx + 1}]({img_ref})",
                f"**Image asset:** `{img_path}`",
            ])

        if lines:
            page_md.extend(["", "### Local OCR Lines With BBox", "", "| bbox | text |", "|---|---|"])
            for item in lines:
                page_md.append(f"| `{item['bbox']}` | {_md_cell(item['text'])} |")

        if is_chart and (api_key or gemini_key or local_vision.available()):
            try:
                p(f"Model Book: vision page {idx + 1}/{page_count}...")
                desc, source = _model_book_vision_page(
                    filepath, idx, local_text or section_text, api_key, gemini_key, page.rect,
                    openrouter_key=_openrouter_api_key,
                )
                if desc:
                    vision_pages += 1
                    page_md.extend(["", f"### Vision Chart Analysis ({source})", "", desc.strip()])
                else:
                    local_only_charts += 1
                    page_md.extend(["", "> Vision returned no chart analysis; local evidence only."])
            except Exception as e:
                local_only_charts += 1
                page_md.extend(["", f"> Vision failed for this chart page: `{e}`"])
        elif is_chart:
            local_only_charts += 1
            page_md.extend(["", "> No vision key set; close/wick/zone and exact arrow-target judgments remain local-evidence only."])
        elif section_text:
            page_md.extend(["", "### Local Text", "", section_text])

        pages.append("\n".join(page_md).strip())

    doc.close()
    summary = (
        "\n\n---\n\n"
        f"> **Model Book summary:** pages={page_count}; chart_like={chart_pages}; "
        f"vision_pages={vision_pages}; local_only_charts={local_only_charts}; "
        f"assets=`{asset_dir}`."
    )
    p("Model Book: complete.")
    return True, "\n\n---\n\n".join(pages) + summary


# ── 3-tier pipeline with selectable Tier 1 ───────────────────────────────────
def convert_pdf_3tier(
    filepath: str,
    api_key: str = "",
    gemini_key: str = "",
    tier1: str = "pymupdf4llm",
    progress_cb=None
) -> tuple[bool, str]:
    """
    Tier 1: pymupdf4llm / OpenDataLoader / MinerU / markitdown → CPU text
    Tier 3: Gemini Flash → Claude review (image-only pages only)
    """
    def p(msg):
        if progress_cb: progress_cb(msg)

    has_pymupdf = False
    try:
        import fitz
        has_pymupdf = True
    except ImportError:
        pass

    # ── Tier 1 ───────────────────────────────────────────────────────────────
    labels = {
        "pymupdf4llm": "PyMuPDF4LLM",
        "opendataloader": "OpenDataLoader",
        "mineru": "MinerU",
        "markitdown": "markitdown",
    }
    p(f"Tier 1: {labels.get(tier1, tier1)} — fast CPU extraction...")

    if tier1 == "pymupdf4llm":
        ok1, content1 = convert_with_pymupdf4llm(filepath)
    elif tier1 == "opendataloader":
        ok1, content1 = convert_with_opendataloader(filepath)
    elif tier1 == "mineru":
        ok1, content1 = convert_with_mineru(filepath)
    else:
        ok1, content1 = _convert_with_markitdown(filepath)

    if not ok1:
        if tier1 == "mineru":
            return False, content1
        p(f"  {tier1} failed, falling back to markitdown...")
        ok1, content1 = _convert_with_markitdown(filepath)

    if ok1:
        p(f"  OK — {len(content1.split())} words extracted")
    else:
        p("  All text extraction failed")
        return False, content1

    # ── Detect image-only gaps ────────────────────────────────────────────────
    if not has_pymupdf:
        p("  PyMuPDF not installed — skipping Vision tier (pip install pymupdf)")
        return True, content1

    page_count     = _get_pdf_page_count(filepath)
    sections       = _split_pdf_by_page(filepath, content1, max(page_count, 1))
    empty_sections = [i for i, s in enumerate(sections) if _is_page_empty(s)]

    p(f"  {len(sections)} sections, {len(empty_sections)} image-only gaps")

    if not empty_sections:
        p("  No gaps — complete.")
        return True, content1

    # ── Tier 2: local OCR (Tesseract, free, no API key needed) ────────────────
    ocr_count = 0
    if check_ocr()["available"]:
        p(f"Tier 2: Local OCR (Tesseract) on {len(empty_sections)} image pages...")
        still_empty = []
        for sec_idx in empty_sections:
            page_ratio = max(page_count, 1) / max(len(sections), 1)
            p_idx = min(int(sec_idx * page_ratio), page_count - 1)
            ok_ocr, ocr_text = _ocr_pdf_page(filepath, p_idx)
            if ok_ocr:
                sections[sec_idx] = f"> 📄 *Tesseract OCR:*\n\n{ocr_text}"
                ocr_count += 1
            else:
                still_empty.append(sec_idx)
        p(f"  OCR filled {ocr_count}/{len(empty_sections)} gaps, {len(still_empty)} remain")
        empty_sections = still_empty
    else:
        p("  Tier 2 skipped (Tesseract not installed)")

    if not empty_sections:
        p("  No gaps after OCR — complete.")
        return True, "\n\n---\n\n".join(s for s in sections if s.strip())

    if not (api_key or gemini_key):
        p(f"  No Vision keys — {len(empty_sections)} image pages left as placeholders")
        p("  Add Gemini/Claude keys in ⚙ Settings to describe image pages")
        return True, "\n\n---\n\n".join(s for s in sections if s.strip())

    # ── Tier 3: Vision cascade ────────────────────────────────────────────────
    p(f"Tier 3: Vision on {len(empty_sections)} image pages (⚡Gemini → 🤖Claude review)...")
    g_count = c_count = gc_count = 0

    for sec_idx in empty_sections:
        page_ratio = max(page_count, 1) / max(len(sections), 1)
        p_idx = min(int(sec_idx * page_ratio), page_count - 1)
        try:
            img_b64 = _render_pdf_page_to_image(filepath, p_idx)
            desc, source = _vision_describe_page(img_b64, p_idx, api_key, gemini_key, openrouter_key=_openrouter_api_key)
            if desc:
                icon = {"openrouter": "🆓", "gemini": "⚡", "claude": "🤖", "openrouter+gemini": "🆓⚡", "openrouter+claude": "🆓🤖", "gemini+claude": "⚡🤖"}.get(source, "👁")
                sections[sec_idx] = f"> {icon} *{source}:*\n\n{desc}"
                if source == "gemini":          g_count += 1
                elif source == "claude":        c_count += 1
                elif source == "gemini+claude": gc_count += 1
        except Exception as ve:
            p(f"  Vision failed page {p_idx}: {ve}")

    p(f"  Done: {g_count}⚡ Gemini, {c_count}🤖 Claude, {gc_count}⚡🤖 reviewed")

    final   = "\n\n---\n\n".join(s for s in sections if s.strip())
    summary = (
        f"\n\n---\n\n> **Pipeline:** {labels.get(tier1, tier1)} text + "
        f"OCR ({ocr_count} 📄 Tesseract) + "
        f"Vision ({g_count}⚡ Gemini + {c_count}🤖 Claude + {gc_count}⚡🤖 Gemini+Claude)"
    )
    return True, final + summary


# Real bug found 2026-07-29: the CLI subprocess fallback below trusted any
# non-empty stdout with returncode 0 as a successful conversion. For image
# files markitdown's CLI path can't run OCR/vision on (no LLM client wired
# into that invocation), it silently echoes the raw file bytes back on
# stdout instead of erroring -- 19 real files (a full wiki/Sources/
# "reference chart examples" folder, ~63MB) ended up as raw PNG binary
# dumped into .md files with just a "# Title" header slapped on, undetected
# until it broke Obsidian's indexer. Known binary magic bytes + a
# non-printable-character ratio check catch this before it's ever trusted
# as real text again, on both the primary and the subprocess path.
_BINARY_MAGIC = (b"\x89PNG", b"\xff\xd8\xff", b"GIF8", b"%PDF", b"PK\x03\x04", b"BM")


def _looks_like_binary_garbage(text: str) -> bool:
    if not text:
        return False
    head = text[:64].encode("utf-8", errors="ignore")
    if any(head.startswith(magic) for magic in _BINARY_MAGIC):
        return True
    sample = text[:4096]
    if not sample:
        return False
    non_printable = sum(1 for ch in sample if ord(ch) < 32 and ch not in "\n\r\t")
    return (non_printable / len(sample)) > 0.05


def _convert_with_markitdown(filepath: str) -> tuple[bool, str]:
    try:
        md      = make_markitdown()
        result  = md.convert(filepath)
        content = result.text_content
        if content and content.strip():
            if _looks_like_binary_garbage(content):
                return False, "Conversion returned binary data, not real text (markitdown has no OCR/vision path for this file type without an LLM client)."
            return True, content
        return False, "Conversion produced no text output."
    except ImportError:
        pass
    except Exception as e:
        return False, f"Conversion error: {str(e) or type(e).__name__}"
    try:
        r = subprocess.run(
            [sys.executable, "-m", "markitdown", filepath],
            capture_output=True, text=True, timeout=PROCESS_TIMEOUT
        )
        if r.returncode == 0 and r.stdout.strip():
            if _looks_like_binary_garbage(r.stdout):
                return False, "Conversion returned binary data, not real text (markitdown has no OCR/vision path for this file type without an LLM client)."
            return True, r.stdout
        return False, r.stderr.strip() or "Conversion failed with no output."
    except Exception as e:
        return False, f"markitdown failed: {e}"


class _HTMLTextExtractor(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        text = (data or "").strip()
        if text:
            self.parts.append(text)


def _xml_texts(raw: bytes, tags: set[str]) -> list[str]:
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return []
    out = []
    for node in root.iter():
        tag = node.tag.rsplit("}", 1)[-1]
        if tag in tags and node.text and node.text.strip():
            out.append(node.text.strip())
    return out


def _convert_ooxml_text(filepath: str, ext: str) -> tuple[bool, str]:
    try:
        with zipfile.ZipFile(filepath) as zf:
            if ext == ".docx":
                parts = []
                for name in ("word/document.xml", "word/footnotes.xml", "word/endnotes.xml"):
                    if name in zf.namelist():
                        parts.extend(_xml_texts(zf.read(name), {"t"}))
                content = "\n\n".join(parts)
                return (True, f"# {Path(filepath).stem}\n\n{content}\n") if content.strip() else (False, "No DOCX text found.")
            if ext == ".pptx":
                slides = sorted(n for n in zf.namelist() if n.startswith("ppt/slides/slide") and n.endswith(".xml"))
                sections = []
                for idx, name in enumerate(slides, start=1):
                    text = "\n".join(_xml_texts(zf.read(name), {"t"})).strip()
                    if text:
                        sections.append(f"## Slide {idx}\n\n{text}")
                content = "\n\n".join(sections)
                return (True, f"# {Path(filepath).stem}\n\n{content}\n") if content else (False, "No PPTX text found.")
            if ext == ".xlsx":
                shared = []
                if "xl/sharedStrings.xml" in zf.namelist():
                    shared = _xml_texts(zf.read("xl/sharedStrings.xml"), {"t"})
                sheets = sorted(n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
                sections = []
                for idx, name in enumerate(sheets, start=1):
                    root = ET.fromstring(zf.read(name))
                    rows = []
                    for row in root.iter():
                        if row.tag.rsplit("}", 1)[-1] != "row":
                            continue
                        vals = []
                        for cell in row:
                            if cell.tag.rsplit("}", 1)[-1] != "c":
                                continue
                            cell_type = cell.attrib.get("t")
                            val = ""
                            for child in cell:
                                if child.tag.rsplit("}", 1)[-1] == "v" and child.text:
                                    val = child.text.strip()
                                    break
                            if cell_type == "s" and val.isdigit() and int(val) < len(shared):
                                val = shared[int(val)]
                            vals.append(val)
                        if any(vals):
                            rows.append("| " + " | ".join(vals) + " |")
                    if rows:
                        sections.append(f"## Sheet {idx}\n\n" + "\n".join(rows))
                content = "\n\n".join(sections)
                return (True, f"# {Path(filepath).stem}\n\n{content}\n") if content else (False, "No XLSX text found.")
    except zipfile.BadZipFile:
        return False, f"{ext.upper()} file is not a readable OOXML zip."
    except Exception as e:
        return False, f"Text-only extraction failed: {e}"
    return False, f"Text-only extraction is not supported for {ext}."


def _convert_with_text_only(filepath: str) -> tuple[bool, str]:
    ext = Path(filepath).suffix.lower()
    if ext in {".docx", ".pptx", ".xlsx"}:
        return _convert_ooxml_text(filepath, ext)
    try:
        raw = Path(filepath).read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        return False, f"Could not read text file: {e}"
    if ext in {".html", ".htm"}:
        parser = _HTMLTextExtractor()
        parser.feed(raw)
        raw = "\n\n".join(parser.parts)
    if raw.strip():
        return True, f"# {Path(filepath).stem}\n\n{raw.strip()}\n"
    return False, "Text-only extraction produced no text."


# ── Background job store ──────────────────────────────────────────────────────
_jobs      = {}
_jobs_lock = threading.Lock()


def _job_dir(job_id: str) -> Path:
    return JOBS_FOLDER / job_id


def _save_persistent_job(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job or not job.get("job_dir"):
            return
        data = {
            "job_id": job_id,
            "label": job.get("label", ""),
            "done": job.get("done", False),
            "success": job.get("success"),
            "running": job.get("running", False),
            "needs_resume": job.get("needs_resume", False),
            "created_at": job.get("created_at"),
            "finished_at": job.get("finished_at"),
            "meta": job.get("meta", {}),
        }
        job_dir = Path(job["job_dir"])
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "job.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _update_job_meta(job_id: str, **updates):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            return
        job.setdefault("meta", {}).update(updates)
    _save_persistent_job(job_id)


def _load_persistent_events(job_dir: Path) -> list[dict]:
    events_path = job_dir / "events.jsonl"
    events = []
    if not events_path.exists():
        return events
    for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return events[-500:]


def _make_job(label="", persistent: bool = False, meta: dict = None):
    with _jobs_lock:
        while True:
            job_id = f"job_{secrets.token_urlsafe(12)}_{label}"
            if job_id not in _jobs:
                break
        job_dir = _job_dir(job_id) if persistent else None
        _jobs[job_id] = {
            "done": False,
            "label": label,
            "events": [],
            "next_event_id": 0,
            "created_at": time.time(),
            "finished_at": None,
            "success": None,
            "running": False,
            "needs_resume": False,
            "meta": dict(meta or {}),
            "job_dir": str(job_dir) if job_dir else "",
        }
    if persistent:
        job_dir.mkdir(parents=True, exist_ok=True)
        _save_persistent_job(job_id)
    return job_id


def _load_persistent_jobs():
    if not JOBS_FOLDER.exists():
        return
    with _jobs_lock:
        for meta_path in JOBS_FOLDER.glob("*/job.json"):
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            job_id = data.get("job_id") or meta_path.parent.name
            if job_id in _jobs:
                continue
            events = _load_persistent_events(meta_path.parent)
            next_id = max([e.get("id", -1) for e in events], default=-1) + 1
            done = bool(data.get("done", False))
            label = data.get("label", "")
            resumable = not done and label in {"yt", "doc"}
            _jobs[job_id] = {
                "done": done,
                "label": label,
                "events": events,
                "next_event_id": next_id,
                "created_at": data.get("created_at") or time.time(),
                "finished_at": data.get("finished_at"),
                "success": data.get("success"),
                "running": False,
                "needs_resume": resumable,
                "meta": data.get("meta", {}),
                "job_dir": str(meta_path.parent),
            }


def _start_youtube_resume(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job or job.get("done") or job.get("running") or job.get("label") != "yt":
            return False
        meta = dict(job.get("meta", {}))
        url = meta.get("url", "")
        options = meta.get("options", {})
        mode = meta.get("mode", "")
        if not url:
            return False
        job["running"] = True
        job["needs_resume"] = False
    _save_persistent_job(job_id)
    target = _run_youtube_transcript_job if mode == "transcript" else _run_youtube_job
    threading.Thread(target=target, args=(job_id, url, options), daemon=True).start()
    return True


def _start_document_resume(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job or job.get("done") or job.get("running") or job.get("label") != "doc":
            return False
        meta = dict(job.get("meta", {}))
        backend = meta.get("backend", "auto")
        filenames = meta.get("filenames", [])
        paths = meta.get("input_paths", [])
        if not paths:
            return False
        job["running"] = True
        job["needs_resume"] = False
    existing = [p for p in paths if p and os.path.exists(p)]
    if len(existing) != len(paths):
        _finish_job(job_id, False, error="Cannot resume PDF job: saved input file is missing.")
        return False
    _save_persistent_job(job_id)
    if len(existing) > 1:
        threading.Thread(
            target=_run_document_batch_job,
            args=(job_id, existing, filenames, backend),
            daemon=True,
        ).start()
    else:
        filename = filenames[0] if filenames else Path(existing[0]).name
        threading.Thread(
            target=_run_document_job,
            args=(job_id, existing[0], filename, backend),
            daemon=True,
        ).start()
    return True


def _start_job_resume(job_id: str):
    with _jobs_lock:
        label = (_jobs.get(job_id) or {}).get("label", "")
    if label == "yt":
        return _start_youtube_resume(job_id)
    if label == "doc":
        return _start_document_resume(job_id)
    return False


def _emit_job(job_id: str, msg: dict):
    job_dir = None
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            return None
        event = dict(msg)
        event["id"] = job["next_event_id"]
        job["next_event_id"] += 1
        job["events"].append(event)
        if len(job["events"]) > 500:
            job["events"] = job["events"][-500:]
        job_dir = Path(job["job_dir"]) if job.get("job_dir") else None
    if job_dir:
        job_dir.mkdir(parents=True, exist_ok=True)
        with (job_dir / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
    return event


def _finish_job(job_id, success, markdown=None, error=None, stats=None):
    with _jobs_lock:
        job = _jobs.get(job_id)
    if not job:
        return
    if success:
        _emit_job(job_id, {"type": "done", "markdown": markdown, "stats": stats})
    else:
        _emit_job(job_id, {"type": "error", "error": error or "Unknown error."})
    job_dir = ""
    with _jobs_lock:
        _jobs[job_id]["done"] = True
        _jobs[job_id]["success"] = success
        _jobs[job_id]["running"] = False
        _jobs[job_id]["needs_resume"] = False
        _jobs[job_id]["finished_at"] = time.time()
        job_dir = _jobs[job_id].get("job_dir", "")
    if success and markdown and job_dir:
        output_path = Path(job_dir) / "output.md"
        output_path.write_text(markdown, encoding="utf-8")
        _update_job_meta(job_id, output_path=str(output_path))
    _save_persistent_job(job_id)


def _cleanup_job(job_id, delay=3600):
    def _do():
        time.sleep(delay)
        with _jobs_lock:
            _jobs.pop(job_id, None)
    threading.Thread(target=_do, daemon=True).start()


def _job_snapshot(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            return None
        return {
            "job_id": job_id,
            "label": job.get("label", ""),
            "done": job.get("done", False),
            "success": job.get("success"),
            "running": job.get("running", False),
            "needs_resume": job.get("needs_resume", False),
            "created_at": job.get("created_at"),
            "finished_at": job.get("finished_at"),
            "events": list(job.get("events", [])),
        }


_awake_lock_active = False


def _jobs_have_active_work() -> bool:
    with _jobs_lock:
        return any(not job.get("done", True) for job in _jobs.values())


def _set_windows_awake(active: bool):
    if os.name != "nt":
        return
    try:
        import ctypes

        es_continuous = 0x80000000
        es_system_required = 0x00000001
        flags = es_continuous | (es_system_required if active else 0)
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def _keep_awake_watchdog():
    if os.name != "nt":
        return
    global _awake_lock_active
    while True:
        active = _jobs_have_active_work()
        if active:
            _set_windows_awake(True)
            _awake_lock_active = True
        elif _awake_lock_active:
            _set_windows_awake(False)
            _awake_lock_active = False
        time.sleep(45)


def _start_keep_awake_watchdog():
    threading.Thread(target=_keep_awake_watchdog, daemon=True).start()


def _cleanup_upload_path(path: str):
    """Remove one uploaded file and its per-upload temp directory."""
    try:
        p = Path(path)
        parent = p.parent
        root = Path(UPLOAD_FOLDER).resolve()
        if p.exists():
            p.unlink()
        if parent.resolve().is_relative_to(root) and parent.resolve() != root:
            shutil.rmtree(parent, ignore_errors=True)
    except Exception:
        pass


def _cleanup_upload_paths(paths: list[str]):
    seen = set()
    for path in paths:
        try:
            parent = str(Path(path).parent.resolve())
        except Exception:
            parent = path
        if parent in seen:
            continue
        seen.add(parent)
        _cleanup_upload_path(path)


def _parse_float(value):
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_int(value):
    try:
        if value is None or value == "":
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _wants_english_output(data) -> bool:
    value = (data.get("output_language") or data.get("transcript_language") or "").strip().lower()
    return value in {"en", "english", "translate_en", "translate_to_english"}


def _video_options(data) -> dict:
    return {
        "frame_interval_sec": _parse_int(data.get("frame_interval")),
        "vision_mode": data.get("vision_mode") or "smart",
        "max_frames": _parse_int(data.get("max_frames")),
        "frame_width": _parse_int(data.get("frame_width")),
        "focus_prompt": (data.get("focus_prompt") or "").strip(),
        "start_sec": _parse_float(data.get("start_sec")),
        "end_sec": _parse_float(data.get("end_sec")),
        "translate_to_english": _wants_english_output(data),
    }


def _extract_youtube_video_id(url: str) -> str:
    patterns = [
        r"(?:v=)([A-Za-z0-9_-]{6,})",
        r"youtu\.be/([A-Za-z0-9_-]{6,})",
        r"shorts/([A-Za-z0-9_-]{6,})",
        r"embed/([A-Za-z0-9_-]{6,})",
    ]
    for pat in patterns:
        m = re.search(pat, url)
        if m:
            return m.group(1)
    return ""


def _fetch_youtube_caption_segments(url: str, start_sec=None, end_sec=None):
    video_id = _extract_youtube_video_id(url)
    if not video_id:
        return None, ""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        from video_analyzer import TranscriptSegment

        api = YouTubeTranscriptApi()
        fetched = api.fetch(video_id, languages=("en",))
        segments = []
        offset = start_sec or 0
        for item in fetched:
            if isinstance(item, dict):
                start = float(item.get("start", 0))
                dur = float(item.get("duration", 0))
                text = (item.get("text", "") or "").strip()
            else:
                start = float(getattr(item, "start", 0))
                dur = float(getattr(item, "duration", 0))
                text = (getattr(item, "text", "") or "").strip()
            if not text:
                continue
            if end_sec is not None and start > end_sec:
                continue
            if start_sec is not None and start + dur < start_sec:
                continue
            segments.append(TranscriptSegment(max(0, start - offset), max(0, start + dur - offset), text))
        return (segments or None), "captions"
    except Exception:
        return None, ""


def _markdown_stats(markdown: str, **extra) -> dict:
    stats = {
        "words":   len((markdown or "").split()),
        "lines":   (markdown or "").count("\n"),
        "chars":   len(markdown or ""),
        "size_kb": round(len((markdown or "").encode()) / 1024, 1),
    }
    stats.update(extra)
    return stats


def _segments_to_markdown(title: str, segments, language: str = "", source: str = "") -> str:
    lines = [f"# {title or 'Transcript'}\n"]
    if language:
        lines.append(f"**Language:** {language}  ")
    if source:
        lines.append(f"**Source:** {source}  ")
    lines.append("\n---\n")
    for seg in segments or []:
        start = getattr(seg, "start", 0)
        end = getattr(seg, "end", 0)
        text = (getattr(seg, "text", "") or "").strip()
        if text:
            lines.append(f"[{start:.1f}s -> {end:.1f}s] {text}")
    return "\n".join(lines).strip() + "\n"


def _normalize_ts(ts: str) -> str:
    return ts.strip().replace(",", ".")


def transcript_text_to_markdown(raw: str, title: str = "Transcript") -> str:
    raw = (raw or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return ""
    blocks = re.split(r"\n\s*\n", raw)
    out = [f"# {title or 'Transcript'}", "", "---", ""]
    timestamp_re = re.compile(r"(.+?)\s+-->\s+(.+)")
    found_timestamps = False
    plain_lines = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        lines = [ln for ln in lines if not ln.isdigit() and not ln.upper().startswith("WEBVTT")]
        if not lines:
            continue
        ts_idx = next((i for i, ln in enumerate(lines) if timestamp_re.search(ln)), None)
        if ts_idx is not None:
            m = timestamp_re.search(lines[ts_idx])
            text = " ".join(lines[ts_idx + 1:]).strip()
            if text:
                found_timestamps = True
                start = _normalize_ts(m.group(1).split()[0])
                end = _normalize_ts(m.group(2).split()[0])
                out.append(f"[{start} -> {end}] {text}")
        else:
            plain_lines.extend(lines)
    if found_timestamps:
        return "\n".join(out).strip() + "\n"
    return f"# {title or 'Transcript'}\n\n{raw}\n"


def _run_transcript_job(job_id: str, raw_text: str, title: str = "Transcript"):
    try:
        _emit_job(job_id, {"type": "progress", "msg": "Formatting transcript into Markdown...", "pct": 30})
        markdown = transcript_text_to_markdown(raw_text, title=title)
        if not markdown:
            _finish_job(job_id, False, error="Transcript is empty.")
            return
        _emit_job(job_id, {"type": "progress", "msg": "Done!", "pct": 100})
        _finish_job(job_id, True, markdown=markdown, stats=_markdown_stats(markdown))
    except Exception as e:
        _finish_job(job_id, False, error=str(e))


def _run_youtube_transcript_job(job_id: str, url: str, options: dict = None):
    def progress(msg, pct=None):
        _emit_job(job_id, {"type": "progress", "msg": msg, "pct": pct or 0})

    with _jobs_lock:
        job = _jobs.get(job_id, {})
        job_dir = job.get("job_dir", "")
        meta = dict(job.get("meta", {}))
        if job:
            job["running"] = True
            job["needs_resume"] = False
    _save_persistent_job(job_id)

    durable = bool(job_dir)
    tmp_dir = str(Path(job_dir) / "download") if durable else tempfile.mkdtemp(prefix="yt_transcript_")
    Path(tmp_dir).mkdir(parents=True, exist_ok=True)
    success_done = False

    try:
        options = options or meta.get("options") or {}
        title = meta.get("raw_title") or "YouTube Transcript"
        progress("Fetching YouTube captions...", 5)
        segments, language = _fetch_youtube_caption_segments(url, options.get("start_sec"), options.get("end_sec"))
        if segments:
            markdown = _segments_to_markdown(title, segments, language=language or "captions", source="YouTube captions")
            _finish_job(job_id, True, markdown=markdown, stats=_markdown_stats(markdown, language=language or "captions"))
            success_done = True
            return

        progress("No usable captions found; downloading audio for Whisper...", 15)
        out_tmpl = os.path.join(tmp_dir, "%(title)s.%(ext)s")
        dl = subprocess.run(
            [sys.executable, "-m", "yt_dlp",
             "--format", "bestaudio/best",
             "--no-playlist", "--output", out_tmpl, url],
            capture_output=True, text=True, timeout=PROCESS_TIMEOUT
        )
        if dl.returncode != 0:
            err = (dl.stderr.strip().splitlines() or ["yt-dlp failed."])[-1]
            _finish_job(job_id, False, error=f"Transcript download failed: {err}")
            return
        files = sorted(Path(tmp_dir).iterdir(), key=os.path.getsize, reverse=True)
        if not files:
            _finish_job(job_id, False, error="Transcript download produced no audio file.")
            return
        audio_path = str(files[0])
        title = Path(audio_path).stem or title
        progress("Converting audio to transcript Markdown with Whisper...", 35)
        ok, markdown = transcribe_audio_file(
            audio_path,
            translate_to_english=bool(options.get("translate_to_english")),
        )
        if ok:
            _finish_job(job_id, True, markdown=markdown, stats=_markdown_stats(markdown))
            success_done = True
        else:
            _finish_job(job_id, False, error=markdown)
    except Exception as e:
        _finish_job(job_id, False, error=str(e))
    finally:
        with _jobs_lock:
            if job_id in _jobs:
                _jobs[job_id]["running"] = False
        _save_persistent_job(job_id)
        if durable and success_done:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            _update_job_meta(job_id, download_deleted=True, stage="done")
        elif not durable:
            shutil.rmtree(tmp_dir, ignore_errors=True)


# ── Background: audio transcription ──────────────────────────────────────────
def _run_audio_job(job_id: str, audio_path: str, options: dict = None):
    def progress(msg, pct=0):
        _emit_job(job_id, {"type": "progress", "msg": msg, "pct": pct})

    try:
        options = options or {}
        translate_to_english = bool(options.get("translate_to_english"))
        w = check_whisper()
        if not w["available"]:
            _finish_job(job_id, False, error="Whisper not installed.\nRun: pip install faster-whisper")
            return

        progress("Translating audio to English with Whisper..." if translate_to_english else "Transcribing audio with Whisper...", 20)
        success, content = transcribe_audio_file(audio_path, translate_to_english=translate_to_english)

        if success:
            stats = {
                "words":   len(content.split()),
                "lines":   content.count("\n"),
                "chars":   len(content),
                "size_kb": round(len(content.encode()) / 1024, 1),
            }
            progress("Done!", 100)
            _finish_job(job_id, True, markdown=content, stats=stats)
        else:
            _finish_job(job_id, False, error=content)
    except Exception as e:
        _finish_job(job_id, False, error=str(e))
    finally:
        _cleanup_upload_path(audio_path)


# ── Background: video transcription (audio-only, no frame analysis) ───────────
def _run_video_audio_job(job_id: str, video_path: str, filename: str, options: dict = None):
    def progress(msg, pct=0):
        _emit_job(job_id, {"type": "progress", "msg": msg, "pct": pct})

    try:
        options = options or {}
        translate_to_english = bool(options.get("translate_to_english"))
        if not check_ffmpeg():
            _finish_job(job_id, False, error=(
                "ffmpeg not found.\nInstall: winget install ffmpeg\nThen restart app.py."
            ))
            return

        w = check_whisper()
        if not w["available"]:
            _finish_job(job_id, False, error="Whisper not installed.\nRun: pip install faster-whisper")
            return

        progress("Extracting audio track...", 15)
        audio_path = video_path + "_audio.wav"
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-i", video_path, "-vn",
                 "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", audio_path],
                capture_output=True, timeout=PROCESS_TIMEOUT
            )
        except FileNotFoundError:
            _finish_job(job_id, False, error="ffmpeg not found on PATH.")
            return

        if not os.path.exists(audio_path) or os.path.getsize(audio_path) == 0:
            _finish_job(job_id, False, error="ffmpeg failed to extract audio track.")
            return

        progress(
            "Translating to English with Whisper (this may take a few minutes)..."
            if translate_to_english else
            "Transcribing with Whisper (this may take a few minutes)...",
            40,
        )
        try:
            success, content = transcribe_audio_file(audio_path, translate_to_english=translate_to_english)
        finally:
            try: os.remove(audio_path)
            except: pass

        if success:
            stats = {
                "words":   len(content.split()),
                "lines":   content.count("\n"),
                "chars":   len(content),
                "size_kb": round(len(content.encode()) / 1024, 1),
            }
            progress("Done!", 100)
            _finish_job(job_id, True, markdown=content, stats=stats)
        else:
            _finish_job(job_id, False, error=content)

    except Exception as e:
        _finish_job(job_id, False, error=str(e))
    finally:
        _cleanup_upload_path(video_path)


def _document_progress_pct(msg: str, current: int) -> int:
    text = msg.lower()
    if "uploaded" in text or "starting" in text:
        return max(current, 12)
    if "loading" in text:
        return max(current, 18)
    if "converting" in text or "parsing" in text or "ocr" in text or "rendering" in text:
        return max(current, 25)
    if "page " in text:
        return min(max(current + 8, 35), 88)
    if "tier 1" in text:
        return max(current, 20)
    if "extracted" in text:
        return max(current, 48)
    if "sections" in text or "gaps" in text:
        return max(current, 58)
    if "tier 3" in text or "vision" in text:
        return max(current, 72)
    if "no gaps" in text or "no vision keys" in text or "complete" in text or "completed" in text:
        return max(current, 90)
    if "done" in text:
        return max(current, 95)
    return min(max(current + 3, 20), 88)


def _backend_label(backend: str, filename: str = "") -> str:
    ext = Path(filename).suffix.lower()
    pdf_labels = {
        "auto": "Auto 3-Tier",
        "model-book": "Model Book Charts",
        "3tier-local-consensus": "Local Consensus 3-Tier",
        "3tier-opendataloader": "OpenDataLoader 3-Tier",
        "3tier-mineru": "MinerU 3-Tier",
        "markitdown": "MarkItDown",
        "marker": "Marker OCR",
        "vision": "Vision",
    }
    if ext != ".pdf":
        doc_labels = {
            "auto": "Auto Document",
            "markitdown": "MarkItDown",
            "text-only": "Text-only",
        }
        return doc_labels.get(backend, backend or "Auto Document")
    return pdf_labels.get(backend, backend or "Auto 3-Tier")


def _run_document_job(job_id: str, doc_path: str, filename: str, backend: str):
    pct = {"value": 12}
    label = _backend_label(backend, filename)
    success_done = False

    def progress(msg):
        pct["value"] = _document_progress_pct(msg, pct["value"])
        _emit_job(job_id, {"type": "progress", "msg": msg, "pct": pct["value"]})

    try:
        _update_job_meta(job_id, stage="processing", backend=backend, filenames=[filename], input_paths=[doc_path])
        _emit_job(job_id, {"type": "progress", "msg": f"Uploaded {filename}. Starting {label}...", "pct": 12})
        success, content = convert_document(
            doc_path, backend=backend, api_key=_api_key, progress_cb=progress
        )
        if success:
            stats = {
                "words":   len(content.split()),
                "lines":   content.count("\n"),
                "chars":   len(content),
                "size_kb": round(len(content.encode()) / 1024, 1),
            }
            _emit_job(job_id, {"type": "progress", "msg": "Done!", "pct": 100})
            _finish_job(job_id, True, markdown=content, stats=stats)
            _update_job_meta(job_id, stage="done")
            success_done = True
        else:
            _finish_job(job_id, False, error=content)
    except Exception as e:
        _finish_job(job_id, False, error=str(e))
    finally:
        with _jobs_lock:
            durable = bool((_jobs.get(job_id) or {}).get("job_dir"))
        if success_done or not durable:
            _cleanup_upload_path(doc_path)


def _run_document_batch_job(job_id: str, doc_paths: list[str], filenames: list[str], backend: str):
    pct = {"value": 8}
    total = len(doc_paths)
    label = _backend_label(backend, filenames[0] if filenames else "")
    success_done = False

    def progress(msg):
        pct["value"] = min(max(pct["value"] + 2, 12), 92)
        _emit_job(job_id, {"type": "progress", "msg": msg, "pct": pct["value"]})

    try:
        _update_job_meta(job_id, stage="processing", backend=backend, filenames=filenames, input_paths=doc_paths)
        _emit_job(job_id, {
            "type": "progress",
            "msg": f"Uploaded {total} PDFs. Starting batch {label}...",
            "pct": 8,
        })
        docs = []
        errors = []
        for idx, path in enumerate(doc_paths, start=1):
            name = filenames[idx - 1] if idx - 1 < len(filenames) else Path(path).name
            base_pct = int(8 + ((idx - 1) / max(total, 1)) * 84)
            pct["value"] = base_pct
            _emit_job(job_id, {
                "type": "progress",
                "msg": f"Batch {idx}/{total}: {name}",
                "pct": base_pct,
            })
            ok, content = convert_document(path, backend=backend, api_key=_api_key, progress_cb=progress)
            if ok:
                docs.append(f"# {Path(name).stem}\n\n<!-- Source file: {name} -->\n\n{content.strip()}")
            else:
                errors.append(f"- {name}: {content}")

        if docs:
            combined = "\n\n---\n\n".join(docs)
            if errors:
                combined += "\n\n---\n\n# Batch warnings\n\n" + "\n".join(errors)
            stats = {
                "words":   len(combined.split()),
                "lines":   combined.count("\n"),
                "chars":   len(combined),
                "size_kb": round(len(combined.encode()) / 1024, 1),
                "files":   len(docs),
                "errors":  len(errors),
            }
            _emit_job(job_id, {"type": "progress", "msg": "Batch done!", "pct": 100})
            _finish_job(job_id, True, markdown=combined, stats=stats)
            _update_job_meta(job_id, stage="done")
            success_done = True
        else:
            _finish_job(job_id, False, error="All batch conversions failed:\n" + "\n".join(errors))
    except Exception as e:
        _finish_job(job_id, False, error=str(e))
    finally:
        with _jobs_lock:
            durable = bool((_jobs.get(job_id) or {}).get("job_dir"))
        if success_done or not durable:
            _cleanup_upload_paths(doc_paths)


# ── Background: deep video analysis ──────────────────────────────────────────
def _video_vision_options(job_id: str, options: dict) -> dict:
    """Frames go through the same free-first cascade as PDF pages, and are kept."""
    def describe(image_path, prompt):
        from video_analyzer import image_to_base64
        text, source = _vision_describe_page(
            image_to_base64(image_path), 0, _api_key, _gemini_api_key,
            openrouter_key=_openrouter_api_key, prompt=prompt)
        if not text:
            return ""
        result = f"{text} _(read by {source})_"
        if source == "local" and second_reading.needed(text):
            result += second_reading.block(image_path, prompt)
        return result

    out = dict(options or {})
    out.setdefault("asset_dir", str(_job_dir(job_id) / "model_book_assets"))
    out.setdefault("asset_ref", f"/api/job-asset/{job_id}/model_book_assets")
    if _openrouter_api_key or _gemini_api_key or _api_key or local_vision.available():
        out["describe"] = describe
        if out.get("vision_mode", "smart") == "smart":   # "smart" skips text-heavy frames, i.e. charts
            out["vision_mode"] = "all"
    return out


def _run_deep_analysis_job(job_id: str, video_path: str, filename: str, options: dict = None):
    from video_analyzer import analyze_video

    def progress(msg, pct=None):
        _emit_job(job_id, {"type": "progress", "msg": msg, "pct": pct or 0})

    try:
        result = analyze_video(
            video_path, filename, progress_callback=progress,
            api_key=_api_key, **_video_vision_options(job_id, options)
        )
        if result.success:
            stats = {
                "words":        len(result.markdown.split()),
                "lines":        result.markdown.count("\n"),
                "chars":        len(result.markdown),
                "size_kb":      round(len(result.markdown.encode()) / 1024, 1),
                "frames":       result.frame_count,
                "dedup_removed": result.dedup_removed,
                "vision_calls": result.vision_calls,
                "duration":     result.duration_sec,
                "language":     result.language,
            }
            _finish_job(job_id, True, markdown=result.markdown, stats=stats)
        else:
            _finish_job(job_id, False, error=result.error or "Analysis failed.")
    except Exception as e:
        _finish_job(job_id, False, error=str(e))
    finally:
        _cleanup_upload_path(video_path)


# ── Background: YouTube download + analyse ───────────────────────────────────
def _run_youtube_job(job_id: str, url: str, options: dict = None):
    from video_analyzer import analyze_video

    def progress(msg, pct=None):
        _emit_job(job_id, {"type": "progress", "msg": msg, "pct": pct or 0})

    with _jobs_lock:
        job = _jobs.get(job_id, {})
        job_dir = job.get("job_dir", "")
        meta = dict(job.get("meta", {}))
        if job:
            job["running"] = True
            job["needs_resume"] = False
    _save_persistent_job(job_id)

    durable = bool(job_dir)
    tmp_dir = str(Path(job_dir) / "download") if durable else tempfile.mkdtemp(prefix="yt_dl_")
    Path(tmp_dir).mkdir(parents=True, exist_ok=True)
    out_tmpl = os.path.join(tmp_dir, "%(title)s.%(ext)s")
    success_done = False

    try:
        options = options or meta.get("options") or {}
        video_path = meta.get("video_path", "")
        filename = meta.get("filename", "")
        raw_title = meta.get("raw_title", "")

        if video_path and os.path.exists(video_path):
            size_mb = os.path.getsize(video_path) / (1024 * 1024)
            progress(f"Resuming from downloaded video ({size_mb:.1f} MB)...", 8)
        else:
            progress("Fetching video info...", 3)
            title_r = subprocess.run(
                [sys.executable, "-m", "yt_dlp", "--print", "%(title)s", "--no-playlist", url],
                capture_output=True, text=True, timeout=PROCESS_TIMEOUT
            )
            raw_title = title_r.stdout.strip() or "YouTube Video"
            safe_title = re.sub(r'[\\/*?:"<>|]', "_", raw_title)[:80]
            filename = safe_title + ".mp4"
            _update_job_meta(job_id, url=url, options=options, raw_title=raw_title, filename=filename, stage="download")

            progress(f"Downloading: {raw_title[:60]}...", 5)
            dl = subprocess.run(
                [sys.executable, "-m", "yt_dlp",
                 "--format", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
                 "--merge-output-format", "mp4",
                 "--no-playlist", "--output", out_tmpl, url],
                capture_output=True, text=True, timeout=PROCESS_TIMEOUT
            )

            if dl.returncode != 0:
                err = (dl.stderr.strip().splitlines() or ["yt-dlp failed."])[-1]
                _finish_job(job_id, False, error=f"Download failed: {err}")
                return

            mp4s = sorted(Path(tmp_dir).glob("*.mp4"), key=os.path.getsize, reverse=True)
            if not mp4s:
                all_files = list(Path(tmp_dir).iterdir())
                if not all_files:
                    _finish_job(job_id, False, error="Download produced no file.")
                    return
                mp4s = sorted(all_files, key=os.path.getsize, reverse=True)

            video_path = str(mp4s[0])
            _update_job_meta(job_id, video_path=video_path, filename=filename, stage="analysis")
            size_mb = os.path.getsize(video_path) / (1024 * 1024)
            progress(f"Downloaded {size_mb:.1f} MB. Starting analysis...", 8)

        transcript_segments, transcript_language = _fetch_youtube_caption_segments(
            url, options.get("start_sec"), options.get("end_sec")
        )
        if transcript_segments:
            progress(f"Using YouTube captions ({len(transcript_segments)} segments); skipping Whisper.", 12)
        else:
            progress("No usable captions found; using local Whisper.", 12)

        result = analyze_video(
            video_path, filename or Path(video_path).name, progress_callback=progress,
            api_key=_api_key,
            transcript_segments=transcript_segments,
            transcript_language=transcript_language,
            **_video_vision_options(job_id, options)
        )
        if result.success:
            stats = {
                "words":        len(result.markdown.split()),
                "lines":        result.markdown.count("\n"),
                "chars":        len(result.markdown),
                "size_kb":      round(len(result.markdown.encode()) / 1024, 1),
                "frames":       result.frame_count,
                "dedup_removed": result.dedup_removed,
                "vision_calls": result.vision_calls,
                "duration":     result.duration_sec,
                "language":     result.language,
            }
            _finish_job(job_id, True, markdown=result.markdown, stats=stats)
            success_done = True
        else:
            _finish_job(job_id, False, error=result.error or "Analysis failed.")

    except Exception as e:
        _finish_job(job_id, False, error=str(e))
    finally:
        with _jobs_lock:
            if job_id in _jobs:
                _jobs[job_id]["running"] = False
        _save_persistent_job(job_id)
        if durable and success_done:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            _update_job_meta(job_id, video_path="", download_deleted=True, stage="done")
        elif not durable:
            shutil.rmtree(tmp_dir, ignore_errors=True)


# ── Shared SSE stream ─────────────────────────────────────────────────────────
def _stream_job(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404

    def _sse_event(event):
        event_id = event.get("id", 0)
        return f"id: {event_id}\ndata: {json.dumps(event)}\n\n"

    def event_stream():
        since = request.args.get("since") or request.headers.get("Last-Event-ID") or "-1"
        try:
            last_sent = int(since)
        except (TypeError, ValueError):
            last_sent = -1
        idle_count = 0
        last_idle = time.time()
        while True:
            with _jobs_lock:
                current = _jobs.get(job_id)
                if not current:
                    break
                events = [e for e in current.get("events", []) if e.get("id", -1) > last_sent]
                still_running = not current.get("done", True)
                label = current.get("label", "job")

            if events:
                for event in events:
                    last_sent = event.get("id", last_sent)
                    yield _sse_event(event)
                    if event.get("type") in ("done", "error"):
                        _cleanup_job(job_id)
                        return
                continue

            if not still_running:
                yield f"data: {json.dumps({'type': 'ping'})}\n\n"
                time.sleep(1)
                continue

            if time.time() - last_idle >= 20:
                idle_count += 1
                if label == "doc":
                    msg = "Still working locally. Some PDF engines do not report internal progress."
                elif label in ("audio", "video"):
                    msg = "Still transcribing locally..."
                elif label in ("deep", "yt"):
                    msg = "Still analyzing locally..."
                else:
                    msg = "Still working locally..."
                idle_event = _emit_job(job_id, {"type": "progress", "msg": msg, "pct": 0, "idle": idle_count})
                if idle_event:
                    last_sent = idle_event.get("id", last_sent)
                    yield _sse_event(idle_event)
                last_idle = time.time()
                continue

            yield f"data: {json.dumps({'type': 'ping'})}\n\n"
            time.sleep(1)

    return Response(
        stream_with_context(event_stream()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )


# ── Helpers ───────────────────────────────────────────────────────────────────
def _save_upload(file) -> str:
    upload_dir = tempfile.mkdtemp(prefix="upload_", dir=UPLOAD_FOLDER)
    safe_name = re.sub(r'[^\w.\-]', '_', Path(file.filename).name)
    tmp_path  = os.path.join(upload_dir, safe_name or f"upload_{secrets.token_hex(6)}")
    file.save(tmp_path)
    return tmp_path


def _save_uploads(files) -> list[str]:
    upload_dir = tempfile.mkdtemp(prefix="upload_batch_", dir=UPLOAD_FOLDER)
    saved = []
    used = set()
    for idx, file in enumerate(files, start=1):
        safe_name = re.sub(r'[^\w.\-]', '_', Path(file.filename).name)
        if not safe_name:
            safe_name = f"upload_{idx}_{secrets.token_hex(4)}"
        stem = Path(safe_name).stem
        suffix = Path(safe_name).suffix
        candidate = safe_name
        n = 2
        while candidate.lower() in used:
            candidate = f"{stem}_{n}{suffix}"
            n += 1
        used.add(candidate.lower())
        tmp_path = os.path.join(upload_dir, candidate)
        file.save(tmp_path)
        saved.append(tmp_path)
    return saved


def _save_uploads_to_dir(files, upload_dir: Path) -> list[str]:
    upload_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    used = set()
    for idx, file in enumerate(files, start=1):
        safe_name = re.sub(r'[^\w.\-]', '_', Path(file.filename).name)
        if not safe_name:
            safe_name = f"upload_{idx}_{secrets.token_hex(4)}.pdf"
        stem = Path(safe_name).stem
        suffix = Path(safe_name).suffix
        candidate = safe_name
        n = 2
        while candidate.lower() in used:
            candidate = f"{stem}_{n}{suffix}"
            n += 1
        used.add(candidate.lower())
        out_path = upload_dir / candidate
        file.save(str(out_path))
        saved.append(str(out_path))
    return saved


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(".", "index.html")


@app.route("/api/status")
def status():
    return jsonify({
        **check_markitdown(),
        "whisper":  check_whisper(),
        "ffmpeg":   check_ffmpeg(),
        "ocr":      check_ocr(),
        "marker":   check_marker(),
        "mineru":   check_mineru(),
    })


@app.route("/api/check-ytdlp")
def check_ytdlp_route():
    return jsonify({"available": _check_ytdlp()})


@app.route("/api/convert", methods=["POST"])
def convert():
    """
    Files/audio/video: converted in background jobs with replayable SSE progress.
    """
    uploaded_files = request.files.getlist("files")
    if not uploaded_files and "file" in request.files:
        uploaded_files = [request.files["file"]]
    uploaded_files = [f for f in uploaded_files if f and f.filename]

    if not uploaded_files:
        return jsonify({"success": False, "error": "No file provided."}), 400

    if len(uploaded_files) > 1:
        exts = [Path(f.filename).suffix.lower() for f in uploaded_files]
        if any(ext != ".pdf" for ext in exts):
            return jsonify({"success": False, "error": "Multi-file conversion currently supports PDFs only."}), 400
        if any(ext not in ALLOWED_EXTENSIONS for ext in exts):
            return jsonify({"success": False, "error": "One or more file types are not supported."}), 400
        backend = request.form.get("backend", "auto")
        filenames = [f.filename for f in uploaded_files]
        job_id = _make_job("doc", persistent=True, meta={
            "kind": "pdf_batch",
            "backend": backend,
            "filenames": filenames,
            "stage": "queued",
        })
        job_dir = Path(_jobs[job_id]["job_dir"])
        tmp_paths = _save_uploads_to_dir(uploaded_files, job_dir / "input")
        _update_job_meta(job_id, input_paths=tmp_paths, stage="uploaded")
        threading.Thread(
            target=_run_document_batch_job,
            args=(job_id, tmp_paths, filenames, backend),
            daemon=True
        ).start()
        return jsonify({"success": True, "job_id": job_id, "async": True, "batch": True})

    file = uploaded_files[0]
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({"success": False, "error": f"File type '{ext}' not supported."}), 400

    # Audio — background job
    if ext in AUDIO_EXTS:
        tmp_path = _save_upload(file)
        options = _video_options(request.form)
        job_id = _make_job("audio")
        threading.Thread(
            target=_run_audio_job,
            args=(job_id, tmp_path, options),
            daemon=True
        ).start()
        return jsonify({"success": True, "job_id": job_id, "async": True})

    # Video (audio-only mode) — background job
    if ext in VIDEO_EXTS:
        tmp_path = _save_upload(file)
        options = _video_options(request.form)
        job_id = _make_job("video")
        threading.Thread(
            target=_run_video_audio_job,
            args=(job_id, tmp_path, file.filename, options),
            daemon=True
        ).start()
        return jsonify({"success": True, "job_id": job_id, "async": True})

    # Documents / images — background job with live progress.
    backend = request.form.get("backend", "auto")
    if ext == ".pdf":
        job_id = _make_job("doc", persistent=True, meta={
            "kind": "pdf",
            "backend": backend,
            "filenames": [file.filename],
            "stage": "queued",
        })
        job_dir = Path(_jobs[job_id]["job_dir"])
        tmp_path = _save_uploads_to_dir([file], job_dir / "input")[0]
        _update_job_meta(job_id, input_paths=[tmp_path], stage="uploaded")
    else:
        tmp_path = _save_upload(file)
        job_id = _make_job("doc")
    threading.Thread(
        target=_run_document_job,
        args=(job_id, tmp_path, file.filename, backend),
        daemon=True
    ).start()
    return jsonify({"success": True, "job_id": job_id, "async": True})


@app.route("/api/convert/stream/<job_id>")
def convert_stream(job_id: str):
    return _stream_job(job_id)


@app.route("/api/transcript", methods=["POST"])
def transcript_upload():
    raw_text = ""
    title = (request.form.get("title") or "Transcript").strip() or "Transcript"
    if "file" in request.files and request.files["file"].filename:
        file = request.files["file"]
        title = Path(file.filename).stem or title
        raw_text = file.read().decode("utf-8", errors="replace")
    else:
        data = request.get_json(silent=True) or {}
        raw_text = data.get("text") or request.form.get("text") or ""
        title = (data.get("title") or title).strip() or "Transcript"
    if not raw_text.strip():
        return jsonify({"success": False, "error": "No transcript text provided."}), 400
    job_id = _make_job("transcript")
    threading.Thread(target=_run_transcript_job, args=(job_id, raw_text, title), daemon=True).start()
    return jsonify({"success": True, "job_id": job_id, "async": True})


@app.route("/api/job/<job_id>")
def job_status(job_id: str):
    job = _job_snapshot(job_id)
    if not job:
        return jsonify({"success": False, "error": "Job not found."}), 404
    if job.get("needs_resume"):
        _start_job_resume(job_id)
        job = _job_snapshot(job_id) or job
    return jsonify({"success": True, **job})


@app.route("/api/job-asset/<job_id>/<path:filename>")
def job_asset(job_id: str, filename: str):
    if not filename.replace("\\", "/").startswith("model_book_assets/"):
        return jsonify({"success": False, "error": "Invalid asset path"}), 400
    root = _job_dir(job_id).resolve()
    target = (root / filename).resolve()
    if target != root and root not in target.parents:
        return jsonify({"success": False, "error": "Invalid asset path"}), 400
    return send_from_directory(root, filename)


@app.route("/api/analyze-video", methods=["POST"])
def analyze_video_route():
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file provided."}), 400
    file = request.files["file"]
    if not file.filename:
        return jsonify({"success": False, "error": "Empty filename."}), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in VIDEO_EXTS:
        return jsonify({"success": False, "error": f"'{ext}' is not a video file."}), 400

    tmp_path = _save_upload(file)
    options = _video_options(request.form)
    job_id   = _make_job("deep")
    threading.Thread(
        target=_run_deep_analysis_job,
        args=(job_id, tmp_path, file.filename, options),
        daemon=True
    ).start()
    return jsonify({"success": True, "job_id": job_id})


@app.route("/api/analyze-video/stream/<job_id>")
def stream_analysis(job_id: str):
    return _stream_job(job_id)


# ── Batch Folder (2026-07-24) ───────────────────────────────────────────────
# Real, local-power-user feature: accepts a raw filesystem folder path
# directly, not an upload — consistent with this app's existing threat
# model (local-only, 127.0.0.1, README's own "Local Security Notes"),
# but worth noting explicitly since every other route requires an
# upload. Reuses batch_convert.py's shared core, not a separate
# implementation from cli_batch_convert.py.

@app.route("/api/batch-folder/scan", methods=["POST"])
def batch_folder_scan():
    data = request.get_json(silent=True) or {}
    folder = (data.get("folder") or "").strip()
    if not folder:
        return jsonify({"success": False, "error": "No folder provided."}), 400
    root = Path(folder)
    if not root.is_dir():
        return jsonify({"success": False, "error": f"'{folder}' is not a real directory."}), 400
    from batch_convert import scan_folder, classify
    files = scan_folder(root)
    by_kind: dict[str, int] = {}
    for f in files:
        k = classify(f)
        by_kind[k] = by_kind.get(k, 0) + 1
    return jsonify({"success": True, "total": len(files), "by_kind": by_kind})


def _run_batch_folder_job(job_id, folder, output_dir, deep_video,
                           translate_to_english, force, pdf_backend, combine_for_llm=False):
    from batch_convert import run_batch

    def on_progress(i, n, result):
        _emit_job(job_id, {
            "type": "progress",
            "msg": f"[{i}/{n}] {result.status}: {Path(result.source).name} ({result.detail})",
            "pct": int(i / max(n, 1) * 100),
        })

    try:
        summary = run_batch(
            Path(folder), Path(output_dir), deep_video, translate_to_english,
            force, pdf_backend, on_progress, combine_for_llm=combine_for_llm,
        )
        _finish_job(job_id, True, markdown=json.dumps(summary.to_dict(), indent=2),
                    stats=summary.to_dict())
    except Exception as e:
        _finish_job(job_id, False, error=str(e))


@app.route("/api/batch-folder/start", methods=["POST"])
def batch_folder_start():
    data = request.get_json(silent=True) or {}
    folder = (data.get("folder") or "").strip()
    output = (data.get("output") or "").strip()
    if not folder:
        return jsonify({"success": False, "error": "No folder provided."}), 400
    root = Path(folder)
    if not root.is_dir():
        return jsonify({"success": False, "error": f"'{folder}' is not a real directory."}), 400

    output_dir = output or str(root.parent / f"{root.name}_markdown")
    deep_video = bool(data.get("deep_video"))
    translate_to_english = bool(data.get("translate_to_english"))
    force = bool(data.get("force"))
    pdf_backend = data.get("pdf_backend") or "auto"
    combine_for_llm = bool(data.get("combine_for_llm"))

    job_id = _make_job("batch_folder")
    threading.Thread(
        target=_run_batch_folder_job,
        args=(job_id, str(root), output_dir, deep_video, translate_to_english, force, pdf_backend,
              combine_for_llm),
        daemon=True,
    ).start()
    return jsonify({"success": True, "job_id": job_id, "output_dir": output_dir})


@app.route("/api/batch-folder/stream/<job_id>")
def batch_folder_stream(job_id: str):
    return _stream_job(job_id)


@app.route("/api/youtube", methods=["POST"])
def youtube_analyze():
    data = request.get_json(silent=True) or {}
    url  = (data.get("url") or "").strip()

    if not url:
        return jsonify({"success": False, "error": "No URL provided."}), 400
    if not re.search(r"(youtube\.com|youtu\.be)", url):
        return jsonify({"success": False, "error": "URL doesn't look like a YouTube link."}), 400
    if not _check_ytdlp():
        return jsonify({"success": False, "error": "yt-dlp not installed.\nRun: pip install yt-dlp"}), 500

    options = _video_options(data)
    mode = (data.get("youtube_mode") or data.get("analysis_mode") or "deep").strip().lower()
    mode = "transcript" if mode in {"transcript", "fast", "fast_transcript"} else "deep"
    job_id = _make_job("yt", persistent=True, meta={
        "url": url,
        "options": options,
        "mode": mode,
        "stage": "queued",
    })
    target = _run_youtube_transcript_job if mode == "transcript" else _run_youtube_job
    threading.Thread(target=target, args=(job_id, url, options), daemon=True).start()
    return jsonify({"success": True, "job_id": job_id})


# ── Settings routes ──────────────────────────────────────────────────────────
@app.route("/api/settings", methods=["GET"])
def get_settings():
    return jsonify({
        "has_api_key":            bool(_api_key),
        "api_key_preview":        (_api_key[:8] + "..." + _api_key[-4:]) if len(_api_key) > 12 else ("set" if _api_key else ""),
        "has_gemini_key":         bool(_gemini_api_key),
        "gemini_key_preview":     (_gemini_api_key[:8] + "..." + _gemini_api_key[-4:]) if len(_gemini_api_key) > 12 else ("set" if _gemini_api_key else ""),
        "has_openrouter_key":     bool(_openrouter_api_key),
        "openrouter_key_preview": (_openrouter_api_key[:8] + "..." + _openrouter_api_key[-4:]) if len(_openrouter_api_key) > 12 else ("set" if _openrouter_api_key else ""),
        "vision_settings":        _vision_settings,
    })


@app.route("/api/settings", methods=["POST"])
def save_settings():
    global _api_key, _gemini_api_key, _openrouter_api_key, _vision_settings
    data = request.get_json(silent=True) or {}

    env_path   = os.path.join(os.path.dirname(__file__), ".env")
    env_lines  = []
    if os.path.exists(env_path):
        with open(env_path) as f:
            env_lines = f.readlines()

    def _update_env(lines, key, value):
        key_found = False
        new_lines = []
        for line in lines:
            if line.strip().startswith(key + "=") or line.strip().startswith(key + " ="):
                if value:
                    new_lines.append(f"{key}={value}\n")
                key_found = True
            else:
                new_lines.append(line)
        if not key_found and value:
            new_lines.append(f"{key}={value}\n")
        return new_lines

    # Claude API key
    if "api_key" in data:
        new_key = data["api_key"].strip()
        _api_key = new_key
        env_lines = _update_env(env_lines, "ANTHROPIC_API_KEY", new_key)

    # Gemini API key
    if "gemini_key" in data:
        new_key = data["gemini_key"].strip()
        _gemini_api_key = new_key
        env_lines = _update_env(env_lines, "GEMINI_API_KEY", new_key)

    # OpenRouter API key
    if "openrouter_key" in data:
        new_key = data["openrouter_key"].strip()
        _openrouter_api_key = new_key
        env_lines = _update_env(env_lines, "OPENROUTER_API_KEY", new_key)

    # Vision cascade settings
    if "vision_settings" in data:
        vs = data["vision_settings"]
        if "quality_threshold" in vs:
            _vision_settings["quality_threshold"] = int(vs["quality_threshold"])
        if "reviewer" in vs:
            _vision_settings["reviewer"] = vs["reviewer"]
        if "primary" in vs:
            _vision_settings["primary"] = vs["primary"]
        if "enabled" in vs:
            # merge, don't replace — one toggle POST must not clobber the others
            for provider in ("openrouter", "gemini", "claude"):
                if provider in vs["enabled"]:
                    val = bool(vs["enabled"][provider])
                    _vision_settings["enabled"][provider] = val
                    env_lines = _update_env(env_lines, f"VISION_{provider.upper()}_ENABLED",
                                             "true" if val else "false")

    # Save .env
    try:
        with open(env_path, "w") as f:
            f.writelines(env_lines)
    except Exception as e:
        return jsonify({"success": False, "error": f"Could not save .env: {e}"}), 500

    return jsonify({"success": True, "message": "Settings saved"})


# ── Startup ───────────────────────────────────────────────────────────────────
_load_persistent_jobs()
_start_keep_awake_watchdog()

if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  MarkItDown Dashboard  *  http://localhost:5000")
    print("=" * 55)
    md  = check_markitdown()
    w   = check_whisper()
    ocr = check_ocr()
    print(f"  {'OK' if md['installed']  else 'XX'} markitdown")
    print(f"  {'OK' if w['available']   else '--'} whisper   ({w['backend'] or 'pip install faster-whisper'})")
    print(f"  {'OK' if ocr['available'] else '--'} tesseract (optional)")
    print(f"  -- ffmpeg / yt-dlp  (checking in background...)")
    print("=" * 55 + "\n")
    app.run(debug=False, port=5000, host="127.0.0.1", threaded=True)
