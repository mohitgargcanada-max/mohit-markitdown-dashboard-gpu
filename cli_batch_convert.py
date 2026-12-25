"""
MarkItDown Dashboard — Headless Batch Folder Converter (2026-07-24)

Walks a folder recursively and converts every supported file (documents,
audio, video) to real Markdown, mirroring the source structure under an
output directory. Runs without Flask — no browser tab needs to stay open,
no SSE connection to keep alive across a run that may take hours (real
concern with videos: faster-whisper transcription runs at roughly
realtime on CPU).

Reuses the same core (batch_convert.py) as the GUI's Batch Folder tab —
not a separate implementation.

Idempotent: safe to re-run after an interruption (laptop sleep, crash) —
already-converted files (output newer than source) are skipped unless
--force is passed.

Usage:
    .\\.venv\\Scripts\\python.exe cli_batch_convert.py <source_folder> [options]

Examples:
    # Dry run — see what would be converted, convert nothing
    .\\.venv\\Scripts\\python.exe cli_batch_convert.py "C:\\path\\to\\wiki\\Sources" --dry-run

    # Real run, output alongside a mirrored structure
    .\\.venv\\Scripts\\python.exe cli_batch_convert.py "C:\\path\\to\\wiki\\Sources" --output "C:\\path\\to\\output"

    # Thorough PDF engine for chart/annotation-heavy PDFs (slower)
    .\\.venv\\Scripts\\python.exe cli_batch_convert.py "C:\\path\\to\\wiki\\Sources" --output "C:\\path\\to\\output" --pdf-backend 3tier-local-consensus

    # Re-convert everything, ignore existing output
    .\\.venv\\Scripts\\python.exe cli_batch_convert.py "C:\\path\\to\\wiki\\Sources" --output "C:\\path\\to\\output" --force
"""
import argparse
import json
import sys
import time
from pathlib import Path

# Real crash (2026-07-28): Windows' default console codepage (cp1252) can't
# encode CJK punctuation that shows up in real filenames in this library
# (e.g. full-width colon U+FF1A) — a single print() of such a filename
# killed the whole batch mid-run, 290/677 files in. Force UTF-8 stdout/
# stderr with lossy fallback instead of a hard crash on the rare character
# that even UTF-8 can't represent to this stream.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from batch_convert import scan_folder, classify, run_batch, output_path_for


def _fmt_eta(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}m"
    return f"{seconds / 3600:.1f}h"


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-convert a folder to Markdown")
    parser.add_argument("source", help="Folder to walk recursively")
    parser.add_argument("--output", default=None,
                         help="Output folder (default: <source>_markdown alongside it)")
    parser.add_argument("--dry-run", action="store_true",
                         help="Scan and classify only, convert nothing")
    parser.add_argument("--force", action="store_true",
                         help="Re-convert even if output already exists and is up to date")
    parser.add_argument("--deep-video", action="store_true",
                         help="Full deep video analysis (frames + OCR + chart reading (free model first, Claude last)) instead of "
                              "fast audio-only transcript. Real cost: much slower, and real "
                              "Anthropic API spend per video if Vision is used. Off by default.")
    parser.add_argument("--combine-for-llm", action="store_true",
                         help="Afterwards, write one self-contained Markdown file per deep-video report, "
                              "with its pictures, into <output>/combined")
    parser.add_argument("--translate", action="store_true",
                         help="Translate non-English audio/video to English via Whisper")
    parser.add_argument("--pdf-backend", default="auto",
                         choices=["auto", "3tier-local-consensus", "3tier-opendataloader",
                                  "3tier-mineru", "markitdown", "marker", "vision", "model-book"],
                         help="PDF conversion engine. 'auto' (default) already does real per-page "
                              "Vision fallback for fully image-only pages, but skips embedded charts "
                              "on pages that also have body text. 'model-book' is purpose-built for "
                              "chart-heavy PDFs (local geometry heuristics detect chart pages, only "
                              "those go to Vision, no Java needed) — the best real choice for a "
                              "model-book archive. '3tier-local-consensus' is also thorough but needs "
                              "Java for OpenDataLoader.")
    parser.add_argument("--json-report", default=None,
                         help="Write the full BatchSummary as JSON to this path")
    parser.add_argument("--only", default=None, choices=["document", "audio", "video"],
                         nargs="+",
                         help="Restrict this run to specific file kinds (e.g. --only document). "
                              "Real need: audio/video transcription runs ~realtime on CPU and "
                              "blocks every file queued behind it in this sequential batch — a "
                              "documents-only pass keeps a PDF run from stalling on a long video.")
    args = parser.parse_args()

    root = Path(args.source).resolve()
    if not root.exists() or not root.is_dir():
        print(f"ERROR: {root} is not a real directory", file=sys.stderr)
        sys.exit(1)

    output_dir = Path(args.output).resolve() if args.output else root.parent / f"{root.name}_markdown"
    only_kinds = set(args.only) if args.only else None

    files = scan_folder(root)
    if only_kinds is not None:
        files = [f for f in files if classify(f) in only_kinds]
    by_kind: dict[str, int] = {}
    for f in files:
        by_kind[classify(f)] = by_kind.get(classify(f), 0) + 1

    print(f"Source: {root}")
    print(f"Output: {output_dir}")
    print(f"Found {len(files)} real files" + (f" (--only {' '.join(sorted(only_kinds))})" if only_kinds else "") + ": " +
          ", ".join(f"{k}={v}" for k, v in sorted(by_kind.items())))
    print(f"PDF backend: {args.pdf_backend}  |  Deep video: {args.deep_video}  |  Force: {args.force}")

    if args.dry_run:
        print("\n--dry-run: not converting anything. Per-file plan:")
        for f in files:
            kind = classify(f)
            out_path = output_path_for(f, root, output_dir)
            already = out_path.exists() and out_path.stat().st_mtime >= f.stat().st_mtime
            action = "SKIP (already converted)" if (already and not args.force) else f"CONVERT ({kind})"
            print(f"  [{action:28s}] {f.relative_to(root)}")
        return

    t0 = time.monotonic()
    total = len(files)

    def on_progress(i, n, result):
        elapsed = time.monotonic() - t0
        eta = (elapsed / i) * (n - i) if i else 0
        print(f"[{i}/{n}] {result.status:18s} {Path(result.source).name}  "
              f"({result.detail})  elapsed={_fmt_eta(elapsed)} eta={_fmt_eta(eta)}")

    summary = run_batch(
        root, output_dir,
        deep_video=args.deep_video,
        translate_to_english=args.translate,
        force=args.force,
        pdf_backend=args.pdf_backend,
        on_progress=on_progress,
        only_kinds=only_kinds,
        combine_for_llm=args.combine_for_llm,
    )

    print(f"\n=== DONE in {_fmt_eta(time.monotonic() - t0)} ===")
    print(f"total={len(summary.results)} converted={len(summary.converted)} "
          f"skipped={len(summary.skipped)} failed={len(summary.failed)}")

    if args.combine_for_llm:
        if summary.combine_error:
            print(f"\nCombine for LLM failed: {summary.combine_error}")
        else:
            print(f"\nCombined for LLM: {len(summary.combined)} file(s) in {output_dir / 'combined'}")

    if summary.failed:
        print("\nFailures:")
        for r in summary.failed:
            print(f"  {r.source}: {r.detail}")

    if args.json_report:
        Path(args.json_report).write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")
        print(f"\nFull report written to {args.json_report}")


if __name__ == "__main__":
    main()
