"""Combine for LLM: one self-contained Markdown file per video, with its pictures.

Reads finished deep-video reports ("# Video Analysis: ..."), never changes them. Each
combined file holds a header, a short summary, slides (from `<name>.slides.md` beside the
report, if any), then the speech in time order with each screen picture and note at the
moment it was shown. Pictures are copied to `images/` under the output folder, so that
folder can be moved anywhere on its own.

Usage: python combine_llm.py <folder of reports> [--output <folder>] [--no-summary]
"""
import argparse
import json
import os
import re
import shutil
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import local_vision

MARKER = "<!-- combined-for-llm -->"
REPEAT_OVERLAP = 0.7
NO_PICTURE = "_(picture not available)_"
_IMAGE = re.compile(r"!\[([^\]]*)\]\((?:<([^>\n]*)>|([^)\s]+))\)")
_LINK = re.compile(r"(?<!!)\[([^\]\n]*)\]\((?:<([^>\n]*)>|([^)\s]+))\)")
_FRAME = re.compile(r"(?m)^(?=### \S+ \[\d)")


def _words(text: str) -> set:
    return set(re.findall(r"\w{3,}", text.lower()))


def _seconds(stamp: str) -> int:
    total = 0
    for part in stamp.split(":"):
        total = total * 60 + int(part)
    return total


def _slug(name: str) -> str:
    return re.sub(r"[\W_]+", "-", name).strip("-").lower() or "video"


def screen_notes(head: str) -> tuple[list[str], int]:
    """Frame sections without the spoken text (the transcript has it); near-repeats of the last kept one are dropped."""
    kept, last, dropped = [], set(), 0
    for part in _FRAME.split(head)[1:]:
        part = re.split(r"(?m)^\*\*Spoken \(", part)[0].rstrip().rstrip("-").rstrip()
        heading, _, rest = part.partition("\n")
        rest = re.sub(r"(?m)^#{1,3} ", "#### ", rest)          # model headings must not outrank the file's
        body = _words(_IMAGE.sub("", rest).split("**Second reading")[0])
        if last and body and len(body & last) / len(body | last) > REPEAT_OVERLAP:
            dropped += 1
            continue
        kept.append(f"{heading}\n{rest}".rstrip())
        last = body
    return kept, dropped


def clean(note: str) -> str:
    """Leave out values the model could not read; the picture above the note still shows them."""
    out, prev = [], None
    for line in note.splitlines():
        if re.search(r"\bunclear\b", line, re.I) and not line.startswith(("#", "![")):
            line = re.sub(r"[\[(][^\[\]()]*\bunclear\b[^\[\]()]*[\])]|\bunclear\b", "", line, flags=re.I)
            line = re.sub(r"(\s*[,|/]\s*){2,}", ", ", line)
            line = re.sub(r"[\s,;|/~-]+$", "", line)
            if not re.sub(r"[\W_]+", "", line) or line.rstrip(" *").endswith(":"):
                continue
        if line.strip() and line == prev:
            continue
        out.append(line)
        prev = line if line.strip() else prev
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out))


def interleave(notes: list[str], transcript: str) -> str:
    """Spoken lines in order, with each screen picture and note placed at the moment it was on screen."""
    events = []
    for note in notes:
        stamp = re.search(r"\[(\d[\d:]*)", note)
        events.append((_seconds(stamp.group(1)) if stamp else 0, 0, note))
    last = 0
    for line in transcript.splitlines():
        stamp = re.match(r"\[(\d[\d:]*) ->", line)
        if not stamp:                       # the "Language" line, blank lines, wrapped speech
            if line.strip() and not line.startswith("*Language:") and events:
                events.append((last, 1, line))
            continue
        last = _seconds(stamp.group(1))
        events.append((last, 1, line))
    out, kind = [], None
    for _, k, text in sorted(events, key=lambda e: e[:2]):
        out += ([""] if k == 0 or kind == 0 else []) + [text]
        kind = k
    return "\n".join(out).strip("\n")


def _localise(text: str, source_dir: Path, images: Path, rel_images: str,
              asset_dir: Path | None, copied: dict) -> str:
    """Copy every linked picture beside the output and leave no link that points outside it."""
    def picture(m):
        target = m.group(2) if m.group(2) is not None else m.group(3)
        found = None
        if "://" not in target:
            for candidate in (source_dir / target, source_dir / urllib.parse.unquote(target),
                              asset_dir / Path(target).name if asset_dir else None):
                if candidate and candidate.is_file():
                    found = candidate.resolve()
                    break
        if not found:
            return NO_PICTURE
        if found not in copied:
            name, n = found.name, 1
            while name in copied.values():
                n += 1
                name = f"{found.stem}-{n}{found.suffix}"
            images.mkdir(parents=True, exist_ok=True)
            shutil.copy2(found, images / name)
            copied[found] = name
        return f"![{m.group(1)}](<{rel_images}/{copied[found]}>)"

    def plain(m):                           # a link read off a screen stays as text, not as a link
        target = m.group(2) if m.group(2) is not None else m.group(3)
        return f"{m.group(1)} (`{target}`)"

    return _LINK.sub(plain, _IMAGE.sub(picture, text))


def local_summary(digest: str) -> str:
    """At most 120 words from the local model; empty when it is not there."""
    if not local_vision.available():
        return ""
    try:
        import gpu_whisper
        gpu_whisper.release()
    except Exception:
        pass
    body = {"model": local_vision.MODEL, "stream": False, "think": False,
            "options": {"num_ctx": 16384, "temperature": 0.1, "num_predict": 400},
            "prompt": "These are notes from one video, in order. In at most 120 words of plain English, "
                      "say which topics and which names it covers. Use only what is here.\n\n" + digest}
    try:
        request = urllib.request.Request(f"{local_vision.URL}/api/generate", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.load(response).get("response", "").strip()
    except Exception:
        return ""                           # a missing summary must not lose the file


def _digest(notes: list[str], transcript: str) -> str:
    """Words for the summary, sampled evenly so the end of a long video is covered."""
    words = " ".join(" ".join(_IMAGE.sub("", n).split()[:60]) for n in notes).split()
    words = words or re.sub(r"(?m)^\[[^\]]*\]", "", transcript).split()
    step = len(words) // 6000 + 1
    return " ".join(w for i, w in enumerate(words) if (i // 60) % step == 0)[:40000]


def combine_report(report: Path, out_file: Path, images: Path, summarize=None,
                   asset_dir: Path | None = None) -> Path:
    """Write one combined file from one report. Pictures go to `images`, linked relatively."""
    report, out_file, images = Path(report), Path(out_file), Path(images)
    if out_file.exists() and not _is_combined(out_file):
        raise FileExistsError(f"{out_file} exists and is not a combined file; not overwriting it")
    head, _, transcript = report.read_text(encoding="utf-8").partition("## Full Transcript")
    notes, dropped = screen_notes(head)
    notes = [clean(n) for n in notes]
    title = (re.search(r"(?m)^# Video Analysis: (.+)$", head) or [None, report.stem])[1].strip()
    duration = (re.search(r"\| Duration \| ([^|]+) \|", head) or [None, "?"])[1].strip()

    rel_images = os.path.relpath(images, out_file.parent).replace("\\", "/")
    copied: dict = {}
    notes = [_localise(n, report.parent, images, rel_images, asset_dir, copied) for n in notes]
    slides = ""
    deck = report.with_name(f"{report.stem}.slides.md")
    if deck.is_file():
        slides = deck.read_text(encoding="utf-8").split("\n", 1)[-1]
        slides = re.sub(r"(?m)^## Slide ", "### Slide ", clean(slides)).strip()
        slides = _localise(slides, deck.parent, images, rel_images, None, copied)

    about = summarize(_digest(notes, transcript)) if summarize else ""
    out = [MARKER, f"# {title}", "", f"- Duration: {duration}",
           f"- Screens: {len(notes)} ({dropped} repeats removed)", "",
           "Figures were read by models from video frames and may be wrong; check the picture. "
           "Values a model could not read are left out. \"Second reading\" blocks are not verified.", ""]
    if about:
        out += ["## Summary (machine-written)", "", about, ""]
    if slides:
        out += ["## Slides", "", slides, ""]
    out += ["## In time order (speech, with what was on screen)", "",
            interleave(notes, _localise(transcript, report.parent, images, rel_images, asset_dir, copied)), ""]
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(out), encoding="utf-8")
    return out_file


def _is_combined(path: Path) -> bool:
    with path.open(encoding="utf-8", errors="replace") as f:
        return f.readline().strip() == MARKER


def is_report(path: Path) -> bool:
    with path.open(encoding="utf-8", errors="replace") as f:
        return f.readline().startswith("# Video Analysis:")


def combine_deck(deck: Path, out_file: Path, images: Path) -> Path:
    """A slide deck with no video of the same name still travels with its pictures."""
    if out_file.exists() and not _is_combined(out_file):
        raise FileExistsError(f"{out_file} exists and is not a combined file; not overwriting it")
    text = clean(deck.read_text(encoding="utf-8")).strip()
    text = _localise(text, deck.parent, images, os.path.relpath(images, out_file.parent).replace("\\", "/"), None, {})
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(f"{MARKER}\n{text}\n", encoding="utf-8")
    return out_file


def write_index(out_dir: Path) -> Path | None:
    index = out_dir / "INDEX.md"
    if index.exists() and not _is_combined(index):
        raise FileExistsError(f"{index} exists and was not written by this tool; not overwriting it")
    lines = [MARKER, "# Video library", "",
             "One file per video: summary, slides, then the speech with each picture at the moment it was shown.", ""]
    for path in sorted(out_dir.rglob("*.md")):
        if path == index or not _is_combined(path):
            continue
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(out_dir).as_posix()
        title = (re.search(r"(?m)^# (.+)$", text) or [None, path.stem])[1]
        duration = (re.search(r"(?m)^- Duration: (.+)$", text) or [None, "slides"])[1]
        about = re.search(r"(?ms)^## Summary \(machine-written\)\n\n(.*?)\n\n## ", text)
        lines += [f"## [{title.replace('[', '(').replace(']', ')')}](<{rel}>)",
                  f"{duration} · {len(text.split()):,} words", ""]
        if about:
            lines += [" ".join(about.group(1).split()), ""]
    out_dir.mkdir(parents=True, exist_ok=True)
    index.write_text("\n".join(lines), encoding="utf-8")
    return index


def combine_folder(source: Path, out_dir: Path, summarize=local_summary, on_progress=None) -> list[Path]:
    """Combine every deep-video report under `source`. Returns the files written."""
    source, out_dir = Path(source).resolve(), Path(out_dir).resolve()
    if source == out_dir:
        raise ValueError("The combined output folder must differ from the folder of reports")
    reports = [p for p in sorted(source.rglob("*.md")) if out_dir not in p.parents and is_report(p)]
    written, taken = [], set()
    for number, report in enumerate(reports, 1):
        folder = report.parent.relative_to(source)
        slug, n = _slug(report.stem), 1
        while (folder, slug) in taken or (folder == Path(".") and slug == "index"):
            n += 1
            slug = f"{_slug(report.stem)}-{n}"
        taken.add((folder, slug))
        written.append(combine_report(report, out_dir / folder / f"{slug}.md",
                                      out_dir / "images" / folder / slug, summarize))
        if on_progress:
            on_progress(number, len(reports), written[-1])
    paired = {r.with_name(f"{r.stem}.slides.md") for r in reports}
    taken = set()
    for deck in sorted(source.rglob("*.slides.md")):
        if deck in paired or out_dir in deck.parents:
            continue
        stem = deck.name.removesuffix(".slides.md")
        slug, n = _slug(stem), 1
        while slug in taken:
            n += 1
            slug = f"{_slug(stem)}-{n}"
        taken.add(slug)
        written.append(combine_deck(deck, out_dir / "guides" / f"{slug}.md", out_dir / "images" / "guides" / slug))
    if written:
        write_index(out_dir)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="One self-contained Markdown file per video, for an LLM")
    parser.add_argument("source", help="Folder holding deep-video reports and their pictures")
    parser.add_argument("--output", help="Output folder (default: <source>/combined)")
    parser.add_argument("--no-summary", action="store_true", help="Skip the local-model summary")
    args = parser.parse_args()
    source = Path(args.source)
    if not source.is_dir():
        sys.exit(f"ERROR: {source} is not a folder")
    out_dir = Path(args.output) if args.output else source / "combined"
    written = combine_folder(source, out_dir, None if args.no_summary else local_summary,
                             lambda i, n, p: print(f"[{i}/{n}] {p.name}", flush=True))
    print(f"{len(written)} combined file(s) in {out_dir.resolve()}" if written
          else "No deep-video reports found (files starting '# Video Analysis:').")
    missing = sum(p.read_text(encoding="utf-8").count(NO_PICTURE) for p in written)
    if missing:
        print(f"WARNING: {missing} picture(s) were not found beside their report and are missing from the output.")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    main()
