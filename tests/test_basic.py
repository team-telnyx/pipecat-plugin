"""Basic tests for pipecat-telnyx plugin."""

import os
import struct
import wave
from io import BytesIO
from unittest.mock import patch

import pytest

from pipecat_telnyx.utils import (
    DEFAULT_CHANNELS,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_SAMPLE_WIDTH,
    STT_ENGINES,
    STT_WS_URL,
    TTS_WS_URL,
    create_wav_header,
    get_api_key,
)


class TestUtils:
    """Test utility functions."""

    def test_get_api_key_from_param(self):
        assert get_api_key("test-key-123") == "test-key-123"

    def test_get_api_key_from_env(self):
        with patch.dict(os.environ, {"TELNYX_API_KEY": "env-key-456"}):
            assert get_api_key() == "env-key-456"

    def test_get_api_key_missing(self):
        with patch.dict(os.environ, {}, clear=True):
            # Remove TELNYX_API_KEY if present
            os.environ.pop("TELNYX_API_KEY", None)
            with pytest.raises(ValueError, match="Telnyx API key is required"):
                get_api_key()

    def test_create_wav_header(self):
        header = create_wav_header()
        assert len(header) > 0
        # Should start with RIFF
        assert header[:4] == b"RIFF"
        # Should contain WAVE
        assert b"WAVE" in header
        # Should contain fmt
        assert b"fmt " in header

    def test_create_wav_header_custom_params(self):
        header = create_wav_header(sample_rate=8000, channels=2, sample_width=2)
        assert header[:4] == b"RIFF"
        # Parse fmt chunk to verify sample rate
        fmt_pos = header.find(b"fmt ")
        assert fmt_pos >= 0
        # Sample rate is at offset fmt_pos + 12
        sr = struct.unpack_from("<I", header, fmt_pos + 12)[0]
        assert sr == 8000

    def test_wav_header_streaming_sizes(self):
        header = create_wav_header()
        # RIFF chunk size should be set to max for streaming
        riff_size = struct.unpack_from("<I", header, 4)[0]
        assert riff_size == 0x7FFFFFFF

    def test_default_constants(self):
        assert DEFAULT_SAMPLE_RATE == 16000
        assert DEFAULT_CHANNELS == 1
        assert DEFAULT_SAMPLE_WIDTH == 2

    def test_stt_engines(self):
        assert "telnyx" in STT_ENGINES
        assert "google" in STT_ENGINES
        assert "deepgram" in STT_ENGINES
        assert "azure" in STT_ENGINES

    def test_ws_urls(self):
        assert "api.telnyx.com" in STT_WS_URL
        assert "speech-to-text" in STT_WS_URL
        assert "api.telnyx.com" in TTS_WS_URL
        assert "text-to-speech" in TTS_WS_URL


class TestSTTServiceInit:
    """Test TelnyxSTTService initialization."""

    def test_invalid_engine(self):
        from pipecat_telnyx.stt import TelnyxSTTService

        with pytest.raises(ValueError, match="Unsupported transcription engine"):
            TelnyxSTTService(api_key="test", transcription_engine="invalid")

    def test_valid_engines(self):
        from pipecat_telnyx.stt import TelnyxSTTService

        for engine in STT_ENGINES:
            stt = TelnyxSTTService(api_key="test", transcription_engine=engine)
            assert stt._settings["transcription_engine"] == engine


class TestTTSServiceInit:
    """Test TelnyxTTSService initialization."""

    def test_default_voice(self):
        from pipecat_telnyx.tts import TelnyxTTSService

        tts = TelnyxTTSService(api_key="test")
        assert tts._voice_id == "Telnyx.NaturalHD.astra"

    def test_custom_voice(self):
        from pipecat_telnyx.tts import TelnyxTTSService

        tts = TelnyxTTSService(api_key="test", voice="ElevenLabs.rachel")
        assert tts._voice_id == "ElevenLabs.rachel"


class TestImports:
    """Test that the package imports work correctly."""

    def test_import_package(self):
        import pipecat_telnyx

        assert hasattr(pipecat_telnyx, "TelnyxSTTService")
        assert hasattr(pipecat_telnyx, "TelnyxTTSService")
        assert hasattr(pipecat_telnyx, "__version__")

    def test_import_stt(self):
        from pipecat_telnyx.stt import TelnyxSTTService

        assert TelnyxSTTService is not None

    def test_import_tts(self):
        from pipecat_telnyx.tts import TelnyxTTSService

        assert TelnyxTTSService is not None
