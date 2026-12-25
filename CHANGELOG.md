# Changelog

## v2.4 - 2026-12-25

- Combine for LLM (`combine_llm.py`): one self-contained Markdown file per deep-video report, speech in time order with each picture and screen note, near-repeat screens and unreadable values removed, pictures copied to `images/`, plus `INDEX.md`. Batch Folder tab toggle, `cli_batch_convert.py --combine-for-llm`, or `python combine_llm.py <folder of reports>`.

## v2.3 - 2026-12-24

- A frame or slide with any [unclear] mark gets a second reading from the free cloud models (OpenRouter list, then Gemini), added under the local text and marked not verified. Claude is not used for this step.
- `python second_reading.py <folder>` adds the same to already converted files.

## v2.2 - 2026-12-24

- Frames are cropped to the shared screen before reading (`crop.py`), so meeting controls, chat and webcam are left out; frames with no clear light area stay whole.
- The frame prompt asks for concise notes and exact numbers, with [unclear] for unreadable digits.

## v2.1 - 2026-12-24

- Chart reading runs on the local GPU first (`muse-glimmer-1.5` through Ollama, `local_vision.py`). Cloud models are used only when the local answer is missing or weak, Claude last.
- Whisper is unloaded before the local model is used; both do not fit a 24 GB card.
- Free OpenRouter tier tries three models in turn.

## v2.0 (GPU) - 2026-12-24

- Whisper runs on an NVIDIA GPU (large-v3, batched) for both plain and deep video paths; CPU is only a fallback. One module decides: `gpu_whisper.py`. `av<17` pinned.
- Deep video frames are read by the same cascade as PDF pages: free OpenRouter model first, Gemini to review weak or failed output, Claude last. Before, video frames went straight to Claude.
- Deep video Markdown keeps the pictures: every kept frame is saved and embedded next to its timestamp. Batch runs put them in `<name>_frames/` beside the `.md`; the web app serves them from the job folder. Frames are kept with no API key too, without descriptions.
- When a model key is set, every kept frame is read; the old "smart" mode skipped text-heavy frames, which charts are.
- Fixed: scene capture returned no frames on ffmpeg 9 (`-vsync` was removed; now `-fps_mode`).
- Duplicate filter loosened (0.92 to 0.98): on 20 minutes of webinar it keeps 13 distinct screens instead of 7.

Batch a folder with pictures:

    python cli_batch_convert.py <folder> --output <folder> --only video --deep-video
