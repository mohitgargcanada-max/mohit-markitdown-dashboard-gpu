"""
Batch folder conversion — shared core, used by both cli_batch_convert.py
and app.py's /api/batch-folder GUI endpoint.

Walks a folder recursively and converts every supported file to real
Markdown output, mirroring the source folder structure. Reuses app.py's
real conversion functions (convert_document / _run_audio_job /
_run_video_audio_job / _run_deep_analysis_job) rather than duplicating
that logic.

SAFETY (checked against app.py's real code before writing this, not
assumed): _run_audio_job / _run_video_audio_job / _run_deep_analysis_job
all delete their input file when done (_cleanup_upload_path /
os.remove in a `finally:` block) — by design, since they normally
receive a temp-uploaded copy from the browser flow. Calling them
directly on real source files would destroy them. This module ALWAYS
copies audio/video sources into a scratch temp directory first and
calls the job functions on the copy, never the original. Document
conversion (convert_document) only ever reads its input, confirmed
separately — no copy needed there.

Idempotent: skips any source file whose corresponding .md output
already exists and is newer than the source, so a long batch run can be
safely resumed after an interruption instead of starting over.
"""
from __future__ import annotations

import json
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import combine_llm
from app import (
    convert_document,
    _run_audio_job,
    _run_video_audio_job,
    _run_deep_analysis_job,
    _make_job,
    _jobs,
    _jobs_lock,
    check_whisper,
    check_ffmpeg,
    ALLOWED_EXTENSIONS,
)

_AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac", ".wma", ".opus"}
_VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".wmv", ".m4v"}
_SKIP_DIR_NAMES = {".git", ".obsidian", "__pycache__", ".markitdown_jobs", "node_modules", ".venv",
                    "model_book_assets"}
# ^ model_book_assets: real finding from testing (2026-07-24) — the
# model-book backend writes its own chart-page JPGs there, alongside
# the source file, not in the output dir. Without this exclusion a
# second batch pass (or a source tree that already has assets from a
# prior single-file conversion) would recursively "convert" its own
# output images as new input — confirmed live, 6 files found instead
# of 1 on a re-run.


def classify(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _VIDEO_EXTS:
        return "video"
    if ext in _AUDIO_EXTS:
        return "audio"
    if ext in ALLOWED_EXTENSIONS:
        return "document"
    return "unsupported"


def scan_folder(root: Path) -> list[Path]:
    """Real recursive walk. Skips known noise directories and any file
    that isn't a real file (symlink loops, etc. — .is_file() guards)."""
    files = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if any(part in _SKIP_DIR_NAMES for part in p.parts):
            continue
        files.append(p)
    return sorted(files)


def output_path_for(source: Path, root: Path, output_dir: Path) -> Path:
    """Mirrors the source folder structure under output_dir, same relative
    path, .md extension. Two different source extensions with the same
    stem (rare but real, e.g. talk.pdf + talk.mp4) would collide — real,
    disclosed limitation, not silently overwritten without knowing."""
    rel = source.relative_to(root)
    return (output_dir / rel).with_suffix(".md")


@dataclass
class BatchResult:
    source: str
    output: str | None
    status: str          # "converted" | "skipped_existing" | "skipped_unsupported" | "failed"
    detail: str = ""
    seconds: float = 0.0


@dataclass
class BatchSummary:
    results: list[BatchResult] = field(default_factory=list)
    combined: list[str] = field(default_factory=list)   # files written by combine-for-LLM
    combine_error: str = ""

    @property
    def converted(self) -> list[BatchResult]:
        return [r for r in self.results if r.status == "converted"]

    @property
    def failed(self) -> list[BatchResult]:
        return [r for r in self.results if r.status == "failed"]

    @property
    def skipped(self) -> list[BatchResult]:
        return [r for r in self.results if r.status.startswith("skipped")]

    def to_dict(self) -> dict:
        return {
            "total":     len(self.results),
            "converted": len(self.converted),
            "failed":    len(self.failed),
            "skipped":   len(self.skipped),
            "results":   [r.__dict__ for r in self.results],
            "combined":  self.combined,
            "combine_error": self.combine_error,
        }


def _run_job_on_copy(source: Path, kind: str, deep_video: bool,
                      translate_to_english: bool, assets: dict | None = None) -> tuple[bool, str]:
    """Copies source into a real scratch temp dir, runs the real app.py
    job function on the COPY, returns (success, markdown_or_error). The
    job function's own cleanup deletes the copy — the original source is
    never touched (see module docstring for why this matters)."""
    scratch = Path(tempfile.mkdtemp(prefix="batch_scratch_"))
    try:
        work_copy = scratch / source.name
        shutil.copy2(source, work_copy)

        job_id = _make_job(f"batch_{kind}")
        options = {"translate_to_english": translate_to_english, **(assets or {})}
        if kind == "audio":
            _run_audio_job(job_id, str(work_copy), options)
        elif kind == "video" and deep_video:
            _run_deep_analysis_job(job_id, str(work_copy), source.name, options)
        else:
            _run_video_audio_job(job_id, str(work_copy), source.name, options)

        with _jobs_lock:
            job = _jobs.get(job_id, {})
            success = bool(job.get("success"))
            events = list(job.get("events", []))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    done = next((e for e in reversed(events) if e.get("type") == "done"), None)
    err  = next((e for e in reversed(events) if e.get("type") == "error"), None)
    if success and done:
        return True, done.get("markdown", "")
    return False, (err or {}).get("error", "unknown failure")


def convert_one(
    source: Path,
    root: Path,
    output_dir: Path,
    deep_video: bool = False,
    translate_to_english: bool = False,
    force: bool = False,
    pdf_backend: str = "auto",
) -> BatchResult:
    """Convert a single real file. Never raises — always returns a
    BatchResult, so one bad file never aborts a batch run.

    pdf_backend: passed straight to convert_document()'s real backend
    router (see app.py::convert_document docstring for the full list:
    auto, 3tier-local-consensus, 3tier-opendataloader, 3tier-mineru,
    markitdown, marker, vision). "auto" already does real per-page Vision
    fallback (Gemini→Claude) for pages with no extractable text — see
    convert_pdf_3tier() — but only for pages that come back fully empty;
    a page with some body text plus an embedded annotated chart image
    won't be flagged as a gap and the chart gets silently skipped even
    with Vision keys configured. "3tier-local-consensus" is slower but
    compares 3 local engines page-by-page and is the better real choice
    for chart/annotation-heavy PDFs specifically — real, disclosed
    tradeoff, not something this function decides for you. "model-book"
    (2026-07-24, Mohit's own addition) is purpose-built for exactly this:
    per-page local geometry heuristics (text density + image ratio +
    vector drawing count) detect chart-like pages specifically and only
    those go to Vision — no Java dependency, unlike 3tier-local-consensus/
    3tier-opendataloader."""
    t0 = time.monotonic()
    out_path = output_path_for(source, root, output_dir)

    if not force and out_path.exists() and out_path.stat().st_mtime >= source.stat().st_mtime:
        return BatchResult(str(source), str(out_path), "skipped_existing",
                            "already converted, source unchanged since")

    kind = classify(source)
    if kind == "unsupported":
        return BatchResult(str(source), None, "skipped_unsupported", source.suffix)

    try:
        if kind == "document":
            ok, content = convert_document(str(source), backend=pdf_backend)
        elif kind == "audio":
            if not check_whisper()["available"]:
                ok, content = False, "whisper not installed (pip install faster-whisper)"
            else:
                ok, content = _run_job_on_copy(source, "audio", deep_video, translate_to_english)
        else:  # video
            if not check_ffmpeg():
                ok, content = False, "ffmpeg not found on PATH"
            elif not check_whisper()["available"]:
                ok, content = False, "whisper not installed (pip install faster-whisper)"
            else:
                frames = f"{out_path.stem}_frames"   # pictures sit beside the Markdown
                assets = {"asset_dir": str(out_path.parent / frames), "asset_ref": frames} if deep_video else None
                ok, content = _run_job_on_copy(source, "video", deep_video, translate_to_english, assets)
    except Exception as e:
        ok, content = False, f"{type(e).__name__}: {e}"

    elapsed = time.monotonic() - t0
    if not ok:
        return BatchResult(str(source), None, "failed", content, elapsed)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")
    return BatchResult(str(source), str(out_path), "converted",
                        f"{len(content.split())} words", elapsed)


def run_batch(
    root: Path,
    output_dir: Path,
    deep_video: bool = False,
    translate_to_english: bool = False,
    force: bool = False,
    pdf_backend: str = "auto",
    on_progress: Callable[[int, int, BatchResult], None] | None = None,
    only_kinds: set[str] | None = None,
    combine_for_llm: bool = False,
) -> BatchSummary:
    """Real, synchronous batch run over every file under root. Calls
    on_progress(index, total, result) after each file, if given, so
    both the CLI and the GUI's SSE stream can report live progress
    without duplicating the walk/convert loop.

    only_kinds: restrict the run to specific classify() kinds
    ("document", "audio", "video"). Real need (2026-07-28): a folder
    with both PDFs and long videos — Whisper transcription runs
    ~realtime on CPU and blocks every file queued behind it, since
    run_batch is sequential. A documents-only pass lets a PDF batch
    finish without an hours-long video silently sitting in the queue.

    combine_for_llm: afterwards, write one self-contained file per deep-video
    report into <output_dir>/combined (see combine_llm.py)."""
    files = scan_folder(root)
    if only_kinds is not None:
        files = [f for f in files if classify(f) in only_kinds]
    summary = BatchSummary()
    for i, f in enumerate(files, 1):
        result = convert_one(f, root, output_dir, deep_video, translate_to_english, force, pdf_backend)
        summary.results.append(result)
        if on_progress:
            on_progress(i, len(files), result)
    if combine_for_llm:
        try:
            written = combine_llm.combine_folder(output_dir, Path(output_dir) / "combined")
            summary.combined = [str(p) for p in written]
        except (OSError, ValueError) as e:   # the conversions above are done; report, do not lose them
            summary.combine_error = str(e)
    return summary
