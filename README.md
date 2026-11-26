# Bangla Voice Assistant — LiveKit local test

A real-time Bangla voice assistant you can talk to, running **fully locally**
on your own PC. No cloud account, no API key, no ESP32 yet.

**Pipeline:** mic → LiveKit → Silero VAD → faster-whisper STT (Bangla)
→ Qwen3 via Ollama (LLM) → Piper TTS (Bangla voice) → speaker.

> **Local test only.** No ESP32, no `robot_id`, no Go/Rust backend in this
> repo. Test with your laptop mic / browser first. Once this works, the
> ESP32 firmware and the backend API will be added to the same repo.

## What runs where

| Part | Where | Model (test default) |
|---|---|---|
| LiveKit server | Your PC (`ws://127.0.0.1:7880`, dev mode) | — |
| VAD | Agent (Python) | Silero VAD (local, ONNX, CPU) |
| STT | Agent (Python) | faster-whisper `base`, language `bn` |
| LLM | Ollama on your PC | `qwen3:1.7b` |
| TTS | Agent (Python) | Piper `bn_BD-google-medium.onnx` |

Why these small models: the test PC is a Ryzen 5 5600G, 16 GB RAM, no
dedicated GPU — everything runs on CPU. `qwen3:1.7b` + Whisper `base`
keeps replies fast enough for a live conversation. See
[Upgrade later](#upgrade-later-bigger-models) for the 4B path.

## Prerequisites (Windows)

1. **Python 3.11–3.13** — https://www.python.org/downloads/
   (tick "Add python.exe to PATH" during install). Check with:
   `python --version`
2. **Ollama** — https://ollama.com/download/windows
3. **Docker Desktop** (optional, only for the LiveKit server) —
   https://www.docker.com/products/docker-desktop/
   Without Docker, download the `livekit-server` binary instead:
   https://github.com/livekit/livekit/releases
4. About **3 GB free disk**: Ollama model ~1.2 GB, Piper voice ~77 MB,
   Whisper `base` ~145 MB (auto-downloaded on first run).

## Setup

```powershell
# 1. Clone the repo and enter it
git clone <your-repo-url>
cd bangla-voice-assistant

# 2. Python virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r agent\requirements.txt

# 3. Environment file
copy .env.example .env

# 4. Ollama model (takes a few minutes on first download)
ollama pull qwen3:1.7b

# 5. Piper Bangla voice (~77 MB)
.\scripts\download_piper_voice.ps1
# Files land in agent\models\ — check agent\models\README.md if this fails.
```

## Run (3 terminals)

**Terminal 1 — LiveKit server (dev mode):**

```powershell
docker compose up
# ...or without Docker:
livekit-server --dev
```

You should see it listening on `ws://127.0.0.1:7880` with key `devkey`.

**Terminal 2 — Ollama** (usually already running as a Windows service;
if not:)

```powershell
ollama serve
ollama list        # should show qwen3:1.7b
```

**Terminal 3 — the agent:**

```powershell
.\.venv\Scripts\Activate.ps1
python agent\agent.py dev
```

Wait for these lines (first run is slow — Whisper downloads, models load):

```
Loading faster-whisper model 'base' (cpu, int8) ...
faster-whisper model 'base' ready.
Loading Piper voice 'bn_BD-google-medium.onnx' ...
Piper voice ready (sample rate 22050 Hz).
```

## Test it

### Option A — browser (recommended)

1. Open the **LiveKit Agents Playground**: https://agents-playground.livekit.io/
2. Enter:
   - URL: `ws://localhost:7880`
   - API Key: `devkey`
   - API Secret: `secret`
3. Click **Connect**, allow the microphone, and speak Bangla, e.g.
   *"আজকের আবহাওয়া কেমন?"*
4. The agent greets you first in Bangla, then answers. Watch Terminal 3.

### Option B — console mode (no browser, no LiveKit server)

```powershell
python agent\agent.py console
```

Talk straight into your PC mic; the reply plays on your PC speakers.
This is the fastest first test — it only needs Ollama + the agent.

## Expected logs

In the agent terminal you should see, for every turn:

```
[STT final] আজকের আবহাওয়া কেমন?
[LLM reply] আজ ঢাকায় রোদ থাকবে, তাপমাত্রা ৩০ ডিগ্রি।
```

If you see `[STT final]` but no `[LLM reply]`, Ollama is not responding —
check Terminal 2. If you see neither, the mic audio is not reaching the
agent — check the Playground connection / mic permission.

## How the code is put together

- `agent/agent.py` — everything: the LiveKit agent, plus two thin custom
  plugins. There is **no official LiveKit plugin** for faster-whisper or
  Piper, so they are implemented here using only the abstract methods
  verified in the installed `livekit-agents 1.8.13` source:
  - STT: subclass `livekit.agents.stt.STT`, implement
    `_recognize_impl(buffer, *, language, conn_options) -> SpeechEvent`.
  - TTS: subclass `livekit.agents.tts.TTS`, implement
    `synthesize(text, *, conn_options) -> ChunkedStream`, whose `_run()`
    pushes Piper's raw PCM bytes into a `tts.AudioEmitter`.
  - LLM: `openai.LLM.with_ollama(model="qwen3:1.7b",
    base_url="http://127.0.0.1:11434/v1")` — Ollama's OpenAI-compatible
    endpoint, so no `ollama` Python package is needed.
  - VAD: `silero.VAD.load()` — **kept, not removed**; it detects when you
    start/stop speaking and enables interruption (barge-in).
  - Entrypoint uses `AgentServer` + `@server.rtc_session(...)`, and
    `session.start(room=ctx.room, agent=...)` connects to the room itself —
    do not also call `await ctx.connect()`.
- `agent/requirements.txt` — pinned versions (livekit-agents 1.8.13).
- `docker-compose.yml` — LiveKit server in `--dev` mode only. Ollama and
  the agent run on the host, not in Docker, for this CPU test.
- `scripts/download_piper_voice.ps1` / `.sh` — Piper voice downloader.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Piper voice not found` | Run `.\scripts\download_piper_voice.ps1`, or copy both files into `agent\models\` (see `agent\models\README.md`). |
| `ollama ... connection refused` / no LLM reply | `ollama serve` in another terminal; `ollama list` must show `qwen3:1.7b`. |
| First reply is very slow (30–60 s) | Normal on first run: Whisper downloads (~145 MB), Ollama loads the model into RAM. Later replies should be a few seconds. |
| Replies are slow every time | Close Chrome / heavy apps to free RAM (16 GB total, the models need ~3 GB free). If still slow, this is the CPU limit — see upgrade note below, or accept the delay for testing. |
| `livekit-server` port 7880 in use | Stop the other LiveKit server / Docker container, or change the port in `docker-compose.yml` and `.env`. |
| Agent hears nothing / no `[STT final]` | Playground: check mic permission and that the room shows 2 participants (you + the agent). Console mode: `python agent\agent.py console --list-devices` to pick the right mic. |
| `python agent\agent.py dev` shows a DeprecationWarning about the CLI | Harmless in livekit-agents 1.8.13. The `dev` / `console` / `start` commands still work; the newer replacement is the `lk` CLI (`lk agent dev`). |
| Bangla STT is wrong / empty | Speak clearly, close to the mic. Whisper `base` is the small test model — `small` is more accurate (see below). |
| STT returns Bangla words in Latin or Devanagari script instead of বাংলা অক্ষর | Known Whisper quirk with Bangla. In a VM test, both `base` (Romanized output) and `small` (Devanagari output) mis-scripted the *synthetic Piper test audio* while getting the sounds roughly right. Real microphone speech may behave better — test with your own voice first. If the wrong script persists on real speech, try `WHISPER_MODEL=small` (already the upgrade path), and if that still fails, consider a larger Whisper model (`large-v3-turbo`) or a Bangla-specific ASR model. |

## Upgrade later (bigger models)

Once the test flow works, for better Bangla quality:

```powershell
ollama pull qwen3:4b
```

Then edit `.env`:

```ini
OLLAMA_MODEL=qwen3:4b
WHISPER_MODEL=small
```

Restart the agent. Expect slower replies on CPU — that is the trade-off.
Do **not** try 7B/8B models on this PC for live voice; they are too slow
without a GPU.

## Project layout

```
bangla-voice-assistant/
├── README.md
├── .env.example
├── docker-compose.yml          # LiveKit server --dev only
├── .gitignore
├── agent/
│   ├── agent.py                # LiveKit agent + faster-whisper + Piper plugins
│   ├── requirements.txt        # pinned deps
│   └── models/
│       └── README.md           # Piper voice files go here (git-ignored)
└── scripts/
    ├── download_piper_voice.ps1
    └── download_piper_voice.sh
```
