# Matsya Aasara AI (మత్స్య ఆసరా) — Phase 1: Real-Time Telugu Voice Agent

**One call. One case. Coordinated assistance.**

Matsya Aasara AI is a Telugu voice-first assistance platform for fishermen's families in Andhra Pradesh, India. Phase 1 implements a full-duplex, real-time Telugu/Tenglish voice conversation pipeline with continuous microphone streaming, server + client VAD, barge-in interruption, and live subtitles.

## Architecture (Phase 1)

- **Frontend (`frontend/`)**: React + TypeScript + Vite + Tailwind CSS
  - Continuous 16 kHz mono PCM microphone capture via Web Audio API (`echoCancellation`, `noiseSuppression`, `autoGainControl`)
  - Gapless 22.05 kHz `linear16` PCM playback with instant `AudioBufferSourceNode` cancellation on barge-in
  - Start Call, End Call, Mic Mute, Speaker Mute, live waveform, state indicators (`Listening`, `Thinking`, `Speaking`), and live subtitles
- **Backend (`backend/`)**: Python + FastAPI + WebSockets + LangGraph
  - `/ws/voice` full-duplex WebSocket orchestrator (`VoiceSessionManager`)
  - **Sarvam AI Saaras v4** (`wss://api.sarvam.ai/speech-to-text-realtime/ws`, `mode=codemix`, `language_code=te-IN`, `vad_signals=true`)
  - **LangGraph + Groq LLM** (`AsyncGroq` streaming sentence chunks in natural spoken Telugu)
  - **Sarvam AI Bulbul v4 Flash** (`wss://api.sarvam.ai/text-to-speech/ws?model=bulbul:v4-flash&send_completion_event=true`, `output_audio_codec=linear16`)

## Setup

### 1. Environment Variables

Copy `.env.example` to `.env` and fill in your real API keys:

```bash
cp .env.example .env
```

Required variables:
- `SARVAM_API_KEY`: Your Sarvam AI subscription key (used exclusively on the backend)
- `GROQ_API_KEY`: Your Groq API key (used exclusively on the backend)

### 2. Backend (with `uv`)

```bash
uv sync --extra dev
uv run uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

### 3. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser and click **Start Call**.

## Testing

```bash
uv run pytest -v
```
