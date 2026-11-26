"""Bangla voice assistant — LiveKit agent (LOCAL TEST ONLY).

Pipeline (all local, CPU-only, no cloud):
    mic audio -> Silero VAD -> faster-whisper STT (Bangla)
              -> Qwen3 via Ollama (LLM) -> Piper TTS (Bangla voice)
              -> speaker audio, all carried by a local LiveKit server.

This file is written against livekit-agents 1.8.13 (pinned in
requirements.txt) and was verified against the installed package source:
  * AgentServer + @server.rtc_session(agent_name=...) entrypoint
    (livekit/agents/worker.py)
  * AgentSession(stt=..., llm=..., tts=..., vad=...) and
    session.start(room=ctx.room, agent=...) — session.start() connects
    to the room itself via the JobContext, so do NOT call
    await ctx.connect() here as well.
  * agents.cli.run_app(server) — `python agent.py dev` / `console` / `start`
  * openai.LLM.with_ollama(model=..., base_url=...) — the LLM is reached
    over Ollama's OpenAI-compatible HTTP endpoint; no `ollama` Python
    package is needed.
  * silero.VAD.load() — Silero VAD, CPU/ONNX, force_cpu=True by default.

There is NO official LiveKit plugin for faster-whisper or Piper, so this
file implements two thin custom plugins, using ONLY the abstract methods
verified in the installed livekit-agents 1.8.13 source:
  * STT: subclass livekit.agents.stt.STT, implement
    _recognize_impl(buffer, *, language, conn_options) -> SpeechEvent.
    (livekit/agents/stt/stt.py — the only abstract method.)
  * TTS: subclass livekit.agents.tts.TTS, implement
    synthesize(text, *, conn_options) -> ChunkedStream, whose _run()
    pushes raw PCM bytes into a tts.AudioEmitter.
    (livekit/agents/tts/tts.py — synthesize() is the only abstract method;
    AudioEmitter.initialize(request_id, sample_rate, num_channels,
    mime_type) + push(bytes) follows the OpenAI plugin's ChunkedStream.)

NOT in this local test: no ESP32, no robot_id, no Go/Rust backend.
Test with the laptop mic / browser first (see README.md).
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import uuid
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from faster_whisper import WhisperModel
from piper import PiperVoice

from livekit import agents, rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    stt,
    tts,
)
from livekit.agents.stt import SpeechData, SpeechEvent, SpeechEventType
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)
from livekit.agents.utils import AudioBuffer, is_given
from livekit.plugins import openai, silero

logger = logging.getLogger("bangla-voice")

# ---------------------------------------------------------------------------
# Config (.env in the project root; every value has a CPU-test default)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:1.7b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
PIPER_MODEL = os.getenv("PIPER_MODEL", "bn_BD-google-medium.onnx")
PIPER_MODEL_PATH = BASE_DIR / "agent" / "models" / PIPER_MODEL

SYSTEM_PROMPT = """তুমি একজন বন্ধুসুলভ বাংলা ভয়েস অ্যাসিস্ট্যান্ট।
সবসময় বাংলায় উত্তর দাও, বাংলা অক্ষরে।
উত্তর সংক্ষিপ্ত রাখো — ১ থেকে ৩ বাক্য।
মার্কডাউন, তালিকা, কোড, সংখ্যার তালিকা বা ইমোজি ব্যবহার করো না,
কারণ তোমার উত্তর মুখে পড়ে শোনানো হবে।
প্রশ্ন বুঝতে না পারলে বিনয়ের সাথে আবার জিজ্ঞেস করো।"""


# ---------------------------------------------------------------------------
# STT — faster-whisper (local, CPU)
# ---------------------------------------------------------------------------
class FasterWhisperSTT(stt.STT):
    """Thin faster-whisper wrapper around livekit.agents.stt.STT.

    LiveKit calls _recognize_impl() once per finished utterance (after
    Silero VAD detects end-of-speech). Audio arrives as 16-bit PCM frames;
    faster-whisper wants a float32 numpy array at 16 kHz, so we combine the
    frames, resample if needed, and transcribe in a worker thread (the
    model call is blocking).
    """

    def __init__(
        self,
        *,
        model_size: str = "base",
        language: str = "bn",
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 0,
    ) -> None:
        super().__init__(
            capabilities=stt.STTCapabilities(streaming=False, interim_results=False)
        )
        self._model_size = model_size
        self._language = language
        logger.info("Loading faster-whisper model '%s' (%s, %s) ...",
                    model_size, device, compute_type)
        # First run downloads the model (~145 MB for 'base') from Hugging Face.
        self._model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
        )
        logger.info("faster-whisper model '%s' ready.", model_size)

    @property
    def model(self) -> str:
        return f"faster-whisper/{self._model_size}"

    @property
    def provider(self) -> str:
        return "faster-whisper"

    def _transcribe(self, audio: np.ndarray, language: str) -> str:
        # beam_size=1 (greedy) is fastest on CPU; vad_filter drops silence.
        segments, _info = self._model.transcribe(
            audio,
            language=language,
            beam_size=1,
            vad_filter=True,
            without_timestamps=True,
        )
        return "".join(seg.text for seg in segments).strip()

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> SpeechEvent:
        lang = language if is_given(language) and isinstance(language, str) else self._language

        frame = rtc.combine_audio_frames(buffer)
        if frame.sample_rate != 16000:
            resampler = rtc.AudioResampler(frame.sample_rate, 16000)
            frames = resampler.push(frame) + resampler.flush()
            frame = rtc.combine_audio_frames(frames)

        pcm = np.frombuffer(frame.data, dtype=np.int16)
        if frame.num_channels == 2:
            pcm = pcm.reshape(-1, 2).mean(axis=1).astype(np.int16)
        audio = pcm.astype(np.float32) / 32768.0

        if audio.size == 0:
            text = ""
        else:
            text = await asyncio.to_thread(self._transcribe, audio, lang)

        logger.info("[STT] %s", text)
        return SpeechEvent(
            type=SpeechEventType.FINAL_TRANSCRIPT,
            request_id=uuid.uuid4().hex[:12],
            alternatives=[SpeechData(language="bn", text=text)],
        )


# ---------------------------------------------------------------------------
# TTS — Piper (local, CPU, Bangla voice bn_BD-google-medium)
# ---------------------------------------------------------------------------
class PiperTTS(tts.TTS):
    """Thin Piper wrapper around livekit.agents.tts.TTS.

    Piper synthesises 16-bit PCM (22050 Hz, mono for this voice). The
    blocking synthesis runs in a worker thread; the resulting PCM bytes are
    pushed into LiveKit's AudioEmitter, which re-chunks them into frames.
    """

    def __init__(self, *, model_path: str | Path) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Piper voice not found: {model_path}\n"
                "Run scripts/download_piper_voice.ps1 (Windows) or "
                "scripts/download_piper_voice.sh (Linux/macOS), or copy "
                "bn_BD-google-medium.onnx + bn_BD-google-medium.onnx.json "
                "into agent/models/ (see agent/models/README.md)."
            )
        logger.info("Loading Piper voice '%s' ...", model_path.name)
        # config_path defaults to model_path + ".json" (verified in piper 1.8.0).
        self._voice = PiperVoice.load(str(model_path))
        self._lock = threading.Lock()
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=self._voice.config.sample_rate,
            num_channels=1,
        )
        logger.info("Piper voice ready (sample rate %d Hz).", self.sample_rate)

    @property
    def model(self) -> str:
        return f"piper/{PIPER_MODEL}"

    @property
    def provider(self) -> str:
        return "piper"

    def _synthesize_sync(self, text: str) -> list[bytes]:
        if not text.strip():
            return []
        with self._lock:
            return [chunk.audio_int16_bytes for chunk in self._voice.synthesize(text)]

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.ChunkedStream:
        return _PiperChunkedStream(tts=self, input_text=text, conn_options=conn_options)


class _PiperChunkedStream(tts.ChunkedStream):
    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        output_emitter.initialize(
            request_id=uuid.uuid4().hex[:12],
            sample_rate=self._tts.sample_rate,
            num_channels=1,
            mime_type="audio/pcm",
        )
        for pcm_bytes in await asyncio.to_thread(self._tts._synthesize_sync, self.input_text):
            output_emitter.push(pcm_bytes)


# ---------------------------------------------------------------------------
# Agent + entrypoint (livekit-agents 1.8.13 API)
# ---------------------------------------------------------------------------
class BanglaAssistant(Agent):
    def __init__(self) -> None:
        super().__init__(instructions=SYSTEM_PROMPT)

    async def on_enter(self) -> None:
        # Short spoken greeting when the agent joins the room.
        self.session.generate_reply(
            instructions="বাংলায় সংক্ষেপে নিজের পরিচয় দাও এবং জিজ্ঞেস করো আমি কীভাবে সাহায্য করতে পারি।"
        )


server = AgentServer()


@server.rtc_session(agent_name="bangla-voice")
async def entrypoint(ctx: JobContext) -> None:
    session = AgentSession(
        stt=FasterWhisperSTT(
            model_size=WHISPER_MODEL,
            language="bn",
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE_TYPE,
        ),
        llm=openai.LLM.with_ollama(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0.7,
        ),
        tts=PiperTTS(model_path=PIPER_MODEL_PATH),
        # Silero VAD — detects start/end of speech, enables interruption.
        vad=silero.VAD.load(),
    )

    def _on_user_input(event) -> None:
        # UserInputTranscribedEvent: .transcript, .is_final
        if event.is_final and event.transcript.strip():
            logger.info("[STT final] %s", event.transcript)

    def _on_item_added(event) -> None:
        # ConversationItemAddedEvent: .item is a ChatMessage.
        item = event.item
        role = getattr(item, "role", None)
        role = getattr(role, "value", role)
        if role == "assistant":
            text = (item.text_content or "").strip()
            if text:
                logger.info("[LLM reply] %s", text)

    session.on("user_input_transcribed", _on_user_input)
    session.on("conversation_item_added", _on_item_added)

    # session.start() connects to the room itself (via the JobContext),
    # so do NOT call await ctx.connect() here as well.
    await session.start(room=ctx.room, agent=BanglaAssistant())


if __name__ == "__main__":
    agents.cli.run_app(server)
