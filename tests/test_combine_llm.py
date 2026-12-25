import base64
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import combine_llm

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")

REPORT = """# Video Analysis: Day 1.mp4

| Property | Value |
|---|---|
| Duration | 1:00 (60s) |

---

## Visual Timeline

### 🎬 [0:00]
![Frame at 0:00](<Day 1_frames/a.png>)

**Visual:** alpha breakout chart with rising volume bars, see [site](http://example.com/x)
**Spoken (0:00-0:30):** repeated speech

### 📝 [0:10]
![Frame at 0:10](<Day 1_frames/b.png>)

**Visual:** alpha breakout chart with rising volume bars, see [site](http://example.com/x)

### 📝 [0:40]
![Frame at 0:40](<Day 1_frames/c.png>)

**Visual:** sector table
## Weekly table
beta sector ranking, price [unclear]
Stop: unclear

### 📝 [0:50]
![Frame at 0:50](<../outside.png>)

**Visual:** gamma closing remarks and questions

---

## Full Transcript

*Language: EN*

[0:05 -> 0:09] first words
[0:45 -> 0:49] later words
"""


class CombineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.src = self.tmp / "src"
        (self.src / "Day 1_frames").mkdir(parents=True)
        for name in "abc":
            (self.src / "Day 1_frames" / f"{name}.png").write_bytes(PNG)
        (self.src / "Day 1.md").write_text(REPORT, encoding="utf-8")
        (self.src / "Extra deck.slides.md").write_text(
            "# Slides: Extra deck\n\n## Slide 1\n![Slide 1](<Day 1_frames/b.png>)\n", encoding="utf-8")
        (self.src / "notes.md").write_text("# Not a report\n", encoding="utf-8")

    def test_self_contained_file_in_time_order(self):
        before = (self.src / "Day 1.md").read_bytes()
        written = combine_llm.combine_folder(self.src, self.tmp / "out", summarize=None)
        self.assertEqual([p.name for p in written], ["day-1.md", "extra-deck.md"])
        self.assertEqual((self.src / "Day 1.md").read_bytes(), before)

        moved = self.tmp / "moved"                  # self-contained: still works elsewhere, sources gone
        shutil.move(self.tmp / "out", moved)
        shutil.rmtree(self.src)
        text = (moved / "day-1.md").read_text(encoding="utf-8")

        order = [text.index(s) for s in ("[0:00]", "first words", "[0:40]", "later words", "[0:50]")]
        self.assertEqual(order, sorted(order))
        self.assertIn("1 repeats removed", text)
        self.assertNotIn("repeated speech", text)
        self.assertNotIn("unclear]", text)
        self.assertNotIn("Stop:", text)
        self.assertIn("#### Weekly table", text)
        self.assertIn("_(picture not available)_", text)

        for md in moved.rglob("*.md"):
            body = md.read_text(encoding="utf-8")
            for target in re.findall(r"\]\(<?([^)>]+)>?\)", body):
                self.assertNotIn("://", target)
                found = (md.parent / target).resolve()
                self.assertTrue(found.is_file() and moved.resolve() in found.parents, target)
        self.assertEqual(sorted(p.name for p in (moved / "images").rglob("*.png")), ["a.png", "b.png", "c.png"])
        self.assertIn("(<day-1.md>)", (moved / "INDEX.md").read_text(encoding="utf-8"))

    def test_rerun_is_stable_and_foreign_files_are_kept(self):
        out = self.src / "combined"                 # the default: inside the source folder
        combine_llm.combine_folder(self.src, out, summarize=None)
        first = (out / "day-1.md").read_text(encoding="utf-8")
        combine_llm.combine_folder(self.src, out, summarize=None)
        self.assertEqual((out / "day-1.md").read_text(encoding="utf-8"), first)
        (out / "day-1.md").write_text("mine\n", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            combine_llm.combine_folder(self.src, out, summarize=None)


if __name__ == "__main__":
    unittest.main()
