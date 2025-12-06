---
title: Whisper STT HF
emoji: 🎙️
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: mit
hardware: zero-a10g
---

# Vonno Transcription API

Hungarian speech-to-text transcription using OpenAI Whisper Large V3.

## Features

- **Model**: OpenAI Whisper Large V3 (best accuracy for Hungarian)
- **GPU**: ZeroGPU (free, dynamic H200 GPU allocation)
- **Languages**: Hungarian, English, German
- **Auth**: API key protection via HF Space secrets

## API Endpoints

### Transcribe Audio

**Endpoint**: `/call/transcribe`

Uses Gradio's two-step API pattern:

1. POST to initiate:
```bash
curl -X POST https://YOUR-SPACE.hf.space/call/transcribe \
  -H "Content-Type: application/json" \
  -d '{"data": [{"path": "/tmp/audio.webm"}, "hungarian", "YOUR_API_KEY"]}'
```

2. GET to retrieve result:
```bash
curl https://YOUR-SPACE.hf.space/call/transcribe/{event_id}
```

**Response**:
```json
{
  "success": true,
  "text": "Transcribed text here...",
  "chunks": [{"timestamp": [0.0, 2.5], "text": "Hello"}]
}
```

### Health Check

**Endpoint**: `/call/health`

```bash
curl -X POST https://YOUR-SPACE.hf.space/call/health \
  -H "Content-Type: application/json" \
  -d '{"data": ["YOUR_API_KEY"]}'
```

## Setup

1. Create a Hugging Face Space with Gradio SDK and ZeroGPU hardware
2. Add `API_KEY` secret in Space Settings → Repository secrets
3. Push this code to the Space repository

## Performance

| Metric | Value |
|--------|-------|
| Cold start | 30-60s (model loading) |
| GPU allocation | Up to 120s per request |
| 1 min audio | ~10-20s transcription |
| Hungarian accuracy | Excellent |
