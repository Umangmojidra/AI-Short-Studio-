<div align="center">

# AI Shorts Studio

### From one creator brief to a narrated, vertical, downloadable short.

*An end-to-end AI video proof of concept for research, scripting, cinematic scene design, image generation, narration, and MP4 delivery.*

`FastAPI` · `Gemini / Ollama / OpenAI-compatible LLMs` · `Hugging Face` · `Edge TTS` · `FFmpeg`

</div>

---

> **The experience:** choose an AI engine, describe the story you want to tell, and receive a polished 9:16 video package—with scene artwork, narration, subtitles, and a final MP4 ready to download.

## Contents

- [What it creates](#what-it-creates)
- [How the pipeline works](#how-the-pipeline-works)
- [Quick start](#quick-start)
- [Choose an AI engine](#choose-an-ai-engine)
- [Configuration](#configuration)
- [Using the web studio](#using-the-web-studio)
- [Generated deliverables](#generated-deliverables)
- [Architecture](#architecture)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Security and privacy](#security-and-privacy)

## What it creates

| Layer | Deliverable | Why it matters |
| --- | --- | --- |
| Story | Story bible and source brief | Keeps the idea, audience, tone, and visual world consistent. |
| Script | Hook, narration, title options, CTA, and pacing | Turns a rough instruction into a short-form narrative. |
| Scenes | Timed vertical scene plan | Gives every image a job and enough narration time. |
| Visuals | Cinematic 9:16 prompts and PNG scene art | Produces mobile-first visual backgrounds. |
| Audio | Per-scene voiceover and SRT subtitles | Keeps narration aligned with each visual. |
| Delivery | `final_short.mp4` | A downloadable vertical video with image motion and narration. |

The default target is a creator-friendly 30, 45, or 60 second short. Hindi briefs are detected automatically and use an appropriate Hindi neural voice for MP4 narration.

## How the pipeline works

```mermaid
flowchart LR
    A[Creator instruction] --> B[Choose AI engine]
    B --> C[Phase 0<br/>Story Bible]
    C --> D[Phase 1<br/>Master Script]
    D --> E[Phase 2<br/>Timed Scene Plan]
    E --> F[Phase 3<br/>Cinematic Image Prompts]
    F --> G[Phase 4<br/>Hugging Face PNGs]
    G --> H[Phase 5<br/>Voiceover + FFmpeg]
    H --> I[Downloadable MP4]
```

### What happens after **Generate**

1. The selected language model converts the creator brief into a structured story and tightly paced narration.
2. The app splits the narration into scenes, each with a precise visual purpose and duration.
3. Hugging Face generates a vertical image for each scene using `FLUX.1-schnell` by default.
4. Edge TTS produces narration for each scene. FFmpeg adds subtle motion, joins the scenes, and writes the final vertical MP4.
5. The UI presents scene outputs, script artifacts, and a video player/download link when export succeeds.

## Quick start

### 1. Prerequisites

- **Python 3.12**
- **FFmpeg** and **FFprobe** available on `PATH` for MP4 export
- A Hugging Face token for live image generation
- One text-generation option: Gemini API key, Ollama, or an OpenAI-compatible API

On Windows, verify the media tools before starting:

```powershell
ffmpeg -version
ffprobe -version
```

### 2. Create and install the environment

```powershell
cd E:\locobotics\IMAGE-01-V1-complete\IMAGE-01-V1
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Configure secrets

Copy `.env.example` to `.env`, then set only the providers you plan to use. Never commit `.env`.

```powershell
Copy-Item .env.example .env
notepad .env
```

### 4. Start the studio

```powershell
python -m uvicorn day01_shorts_app.main:app --host 127.0.0.1 --port 8010 --reload
```

Open [http://127.0.0.1:8010](http://127.0.0.1:8010) and create a short from the browser UI.

If port `8010` is already in use, choose another free port, for example `8011`.

```powershell
python -m uvicorn day01_shorts_app.main:app --host 127.0.0.1 --port 8011 --reload
```

## Choose an AI engine

The first section of the UI lets the creator decide which engine powers the complete text pipeline: story, script, scenes, and visual prompts.

| UI choice | Best for | Required setup |
| --- | --- | --- |
| **Gemini API** | Fast cloud text generation | A Google Gemini API key. |
| **Local Qwen3 (Ollama)** | Private/offline-friendly development | Ollama running locally and a pulled Qwen3 model. |
| **Other API** | OpenAI-compatible providers | Base URL, API key, and model ID. |
| **Demo mode** | Reliable presentations without external services | No keys or network required; uses packaged sample content and local PNG visuals. |

### Gemini API

```dotenv
GEMINI_API_KEY=your_gemini_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

The UI key takes priority for that one request. If its key field is blank, the server uses `GEMINI_API_KEY` from `.env`. Gemini requests are **text-only** in this application—Google Search grounding is intentionally not used, so a Search-grounding quota is not required.

### Local Qwen3 with Ollama

```powershell
ollama pull qwen3:1.7b
ollama serve
```

```dotenv
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=qwen3:1.7b
OLLAMA_TIMEOUT_SECONDS=900
```

If `ollama serve` says the port is already in use, Ollama is normally already running. Check it with:

```powershell
ollama list
```

### Other OpenAI-compatible API

Select **Other API** in the UI and enter the provider base URL, API key, and model name. The server keeps these credentials in memory for the request; it does not write them into `.env`.

## Configuration

This is the smallest useful `.env` configuration for the full live pipeline:

```dotenv
# Gemini (only needed when Gemini is selected)
GEMINI_API_KEY=your_gemini_key_here
GEMINI_MODEL=gemini-3.5-flash-lite

# Local Ollama (only needed when Local Qwen3 is selected)
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=qwen3:1.7b
OLLAMA_TIMEOUT_SECONDS=900

# Hugging Face image generation (required for live scene images)
HF_TOKEN=your_huggingface_token_here
HF_IMAGE_MODEL=black-forest-labs/FLUX.1-schnell
```

`HF_IMAGE_MODEL` is passed directly to Hugging Face's `InferenceClient`. If a hosted model is retired, change it to a currently supported text-to-image model available to your token/provider.

## Using the web studio

1. Pick Gemini, Local Qwen3, another compatible API, or Demo mode.
2. Describe the video in natural language. Include subject, desired language, mood, audience, and visual moments where helpful.
3. Choose duration and submit the request.
4. Review the generated narrative, scene plan, images, and warnings in the results panel.
5. Play or download the completed MP4 from the final-video area.

### Example brief

```text
Create a cinematic Hindi science-explainer short: what would happen if Earth
stopped rotating for five seconds? Start with a dramatic hook, explain inertia
in simple conversational Hindi, and use a suspenseful documentary tone.
Show a spinning Earth, a sudden stop, flying objects, ocean and atmosphere
effects, then Earth returning to normal.
```

## Generated deliverables

Every run is saved beneath `outputs/` in its own timestamped project directory.

```text
outputs/
└── YYYYMMDD-HHMMSS-topic-slug/
    ├── package.json              # Full structured pipeline result
    ├── storyboard.md             # Human-readable storyboard
    ├── prompt_package.json       # Reusable image prompts
    ├── sync_manifest.json        # Scene-to-narration timing
    ├── narration.srt             # Subtitle timings
    ├── images/
    │   ├── SSCN001.png
    │   └── ...
    ├── audio/
    │   ├── SSCN001.mp3
    │   └── ...
    ├── video_export.json         # Export metadata and durations
    └── final_short.mp4           # Final 1080 × 1920 narrated video
```

The browser returns static URLs for rendered scenes and the final MP4, making it easy to preview and download the result during a demo.

## Architecture

```text
day01_shorts_app/       FastAPI routes and browser studio
phase0/                 Story bible generation
phase1/                 Master script and pacing validation
phase2/                 Time-coded scene planning
phase3/                 Visual prompt package generation
phase4/                 Render artifact and sync helpers
phase5_video/           Edge TTS + FFmpeg video assembly
utils/                  Provider clients, image client, shared helpers
web/                    HTML, CSS, and browser-side interaction
tests/                  Automated tests
```

### Design decisions

- **Provider flexibility:** text generation is selected per request, so a demo can switch between cloud and local engines without redeploying.
- **Structured hand-offs:** each phase produces typed, inspectable data rather than passing unstructured text downstream.
- **Presentation resilience:** Demo mode avoids keys and external calls; it is ideal for a proof-of-concept presentation.
- **Asset ownership:** each run gets an isolated output folder, so generated files are easy to inspect, share, or archive.

## Testing

Run the automated suite from the activated virtual environment:

```powershell
python -m pytest -q
```

For a quick no-key smoke test, choose **Demo mode** in the UI. It exercises the package, local image assets, narration/video export path (provided FFmpeg and Edge TTS connectivity are available), and result rendering without calling an LLM or Hugging Face.

## Troubleshooting

| Symptom | Cause | Resolution |
| --- | --- | --- |
| `WinError 10013` when starting Uvicorn | The requested app port is blocked or reserved. | Start on another port such as `8011`. |
| `Couldn't reach Ollama` | Ollama is not listening at the configured host. | Run `ollama serve`, then confirm with `ollama list`. |
| `bind ... 11434` from `ollama serve` | Ollama already owns its default port. | Do not start another server; use `ollama list` and run the app again. |
| Ollama request times out | A local model is slow, cold-starting, or too large for available hardware. | Use `qwen3:1.7b`, wait for the first load, or raise `OLLAMA_TIMEOUT_SECONDS`. |
| `cannot import name 'genai' from 'google'` | The Gemini SDK is missing or a conflicting `google` package is installed. | Activate `venv`, then run `python -m pip install --upgrade google-genai`. |
| Gemini `404 NOT_FOUND` for a model | The selected model has been retired or is unavailable to the account. | Set `GEMINI_MODEL` or the UI model field to a currently supported model, such as `gemini-3.5-flash-lite` where available. |
| Hugging Face `HTTP 410` | The selected hosted image model was deprecated. | Update `HF_IMAGE_MODEL` to an available model. The default is `black-forest-labs/FLUX.1-schnell`. |
| `Please install Pillow` | Image decoding support is missing. | Run `python -m pip install Pillow`. |
| `No audio was received` | Edge TTS could not obtain audio for the selected voice or network. | Confirm internet access, restart the app, and try the auto-selected language voice again. |
| `ffmpeg` / `ffprobe` not found | FFmpeg is not installed or not on `PATH`. | Install FFmpeg, add its `bin` directory to `PATH`, then open a new terminal. |
| MP4 is absent but other outputs exist | Video export encountered an optional media-stage failure. | Check the UI warning and server console; the script and image artifacts are preserved. |

## Security and privacy

- Keep all long-lived API keys in `.env`; `.env` must remain untracked.
- Never paste a real key into source code, screenshots, commits, or README examples.
- Keys typed into the UI are used only for the active request. For repeatable local use, prefer `.env`.
- Rotate a key immediately if it has been exposed in a terminal capture, chat, repository, or shared archive.
- Generated images, audio, scripts, and video are written to the local `outputs/` directory. Review them before sharing.

## Operational notes

- Live image generation requires Hugging Face availability and a valid token.
- MP4 rendering requires both FFmpeg and Edge TTS availability. It produces narration and image motion; background music and burned-in subtitle styling are not currently part of the MP4 export.
- Generated content should be reviewed for factual accuracy, rights, and suitability before publishing.
- Provider model availability and quotas change over time. Treat model IDs in `.env.example` as sensible defaults, not permanent guarantees.

---

<div align="center">

Built for fast creative iteration, reliable demos, and a clear path from idea to vertical video.

</div>
