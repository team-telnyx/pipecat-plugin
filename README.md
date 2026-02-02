# pipecat-telnyx

Telnyx STT and TTS plugin for the [Pipecat](https://github.com/pipecat-ai/pipecat) voice AI framework.

Provides real-time speech-to-text (STT) and text-to-speech (TTS) services using [Telnyx's WebSocket APIs](https://developers.telnyx.com/docs/voice/programmable-voice), enabling low-latency voice AI agents.

## Features

- **Speech-to-Text (STT)** — Streaming transcription via WebSocket with support for multiple engines:
  - Telnyx (in-house, best accuracy + lowest latency)
  - Google
  - Deepgram (nova-2, nova-3, flux)
  - Azure
- **Text-to-Speech (TTS)** — Streaming synthesis via WebSocket with voices from:
  - Telnyx Natural / NaturalHD
  - AWS Neural (Amazon Polly)
  - Azure Neural / Neural HD
  - ElevenLabs
  - MiniMax
- **Production-ready** — Proper error handling, reconnection logic, logging with loguru
- **Pipecat-native** — Follows Pipecat conventions (frame types, method signatures, metrics)

## Installation

```bash
pip install pipecat-telnyx
```

Or install with development dependencies:

```bash
pip install pipecat-telnyx[dev]
```

For MP3 decoding in TTS, you need one of:
- `pydub` + `ffmpeg` (recommended)
- `miniaudio` (`pip install miniaudio`)
- `ffmpeg` on PATH

## Quick Start

```python
from pipecat_telnyx import TelnyxSTTService, TelnyxTTSService

# Speech-to-Text
stt = TelnyxSTTService(
    api_key="YOUR_TELNYX_API_KEY",  # or set TELNYX_API_KEY env var
    transcription_engine="telnyx",   # telnyx | google | deepgram | azure
    language="en",
)

# Text-to-Speech
tts = TelnyxTTSService(
    api_key="YOUR_TELNYX_API_KEY",
    voice="Telnyx.NaturalHD.astra",
)
```

### Pipeline Example

```python
from pipecat.pipeline.pipeline import Pipeline
from pipecat.services.openai.llm import OpenAILLMService

pipeline = Pipeline([
    transport.input(),
    stt,
    OpenAILLMService(api_key="...", model="gpt-4o"),
    tts,
    transport.output(),
])
```

See [`examples/telnyx_voice_agent.py`](examples/telnyx_voice_agent.py) for a complete working example.

## API Reference

### TelnyxSTTService

```python
TelnyxSTTService(
    api_key: str = None,              # Telnyx API key (or TELNYX_API_KEY env var)
    transcription_engine: str = "telnyx",  # STT engine
    language: str = "en",             # Language code
    sample_rate: int = 16000,         # Audio sample rate
)
```

**Transcription engines:** `telnyx`, `google`, `deepgram`, `azure`

The STT service connects to `wss://api.telnyx.com/v2/speech-to-text/transcription` and streams audio as WAV. It produces:
- `TranscriptionFrame` for final transcriptions
- `InterimTranscriptionFrame` for intermediate results

### TelnyxTTSService

```python
TelnyxTTSService(
    api_key: str = None,              # Telnyx API key (or TELNYX_API_KEY env var)
    voice: str = "Telnyx.NaturalHD.astra",  # Voice identifier
    sample_rate: int = 16000,         # Output sample rate
)
```

**Voice format:** `{Provider}.{Tier}.{VoiceName}` (e.g., `Telnyx.NaturalHD.astra`, `ElevenLabs.rachel`)

The TTS service connects to `wss://api.telnyx.com/v2/text-to-speech/speech`, sends text, and receives base64-encoded MP3 audio chunks that are decoded to raw PCM. It produces:
- `TTSStartedFrame` at the beginning of synthesis
- `TTSAudioRawFrame` for each audio chunk
- `TTSStoppedFrame` when synthesis completes

## Configuration

### Environment Variables

| Variable | Description |
|---|---|
| `TELNYX_API_KEY` | Your Telnyx API key (alternative to passing `api_key=`) |

### Event Handlers

Both services support Pipecat event handlers:

```python
@stt.event_handler("on_connected")
async def on_stt_connected(stt):
    logger.info("STT connected")

@stt.event_handler("on_disconnected")
async def on_stt_disconnected(stt):
    logger.info("STT disconnected")

@stt.event_handler("on_connection_error")
async def on_stt_error(stt, error):
    logger.error(f"STT error: {error}")
```

## Development

```bash
git clone https://github.com/team-telnyx/pipecat-plugin.git
cd pipecat-plugin
pip install -e ".[dev]"
pytest
```

## License

MIT — see [LICENSE](LICENSE).

## Links

- [Telnyx Developer Docs](https://developers.telnyx.com)
- [Telnyx STT API](https://developers.telnyx.com/docs/voice/programmable-voice/stt-standalone)
- [Telnyx TTS API](https://developers.telnyx.com/docs/voice/programmable-voice/tts-standalone)
- [Pipecat Framework](https://github.com/pipecat-ai/pipecat)
