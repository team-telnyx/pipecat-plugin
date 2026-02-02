"""Shared utilities for Telnyx Pipecat services."""

import io
import os
import struct
import wave
from typing import Optional

from loguru import logger

# Default audio parameters for Telnyx services
DEFAULT_SAMPLE_RATE = 16000
DEFAULT_CHANNELS = 1
DEFAULT_SAMPLE_WIDTH = 2  # 16-bit PCM

# Telnyx API base URLs
STT_WS_URL = "wss://api.telnyx.com/v2/speech-to-text/transcription"
TTS_WS_URL = "wss://api.telnyx.com/v2/text-to-speech/speech"

# Supported STT engines
STT_ENGINES = ("telnyx", "google", "deepgram", "azure")


def get_api_key(api_key: Optional[str] = None) -> str:
    """Resolve the Telnyx API key from parameter or environment.

    Args:
        api_key: Explicit API key. If None, reads from TELNYX_API_KEY env var.

    Returns:
        The resolved API key.

    Raises:
        ValueError: If no API key is found.
    """
    key = api_key or os.environ.get("TELNYX_API_KEY")
    if not key:
        raise ValueError(
            "Telnyx API key is required. Pass api_key= or set the TELNYX_API_KEY "
            "environment variable."
        )
    return key


def create_wav_header(
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = DEFAULT_CHANNELS,
    sample_width: int = DEFAULT_SAMPLE_WIDTH,
) -> bytes:
    """Create a WAV header for streaming PCM audio to Telnyx STT.

    The Telnyx STT WebSocket expects a WAV header at the start of the stream
    when using input_format=wav. We send a header with a very large data size
    to indicate streaming (the actual length is unknown upfront).

    Args:
        sample_rate: Audio sample rate in Hz.
        channels: Number of audio channels.
        sample_width: Sample width in bytes (2 = 16-bit PCM).

    Returns:
        WAV header bytes.
    """
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        # Write a minimal wav — we just need the header
        wf.writeframes(b"")
    header = buf.getvalue()

    # Patch the RIFF chunk size and data chunk size to max values
    # so the server treats this as a streaming WAV
    # RIFF size at offset 4, data size at offset 40
    header = bytearray(header)
    struct.pack_into("<I", header, 4, 0x7FFFFFFF)  # RIFF chunk size
    # Find 'data' subchunk — it's at the end of the header
    data_pos = header.find(b"data")
    if data_pos >= 0:
        struct.pack_into("<I", header, data_pos + 4, 0x7FFFFFFF)  # data chunk size

    return bytes(header)
