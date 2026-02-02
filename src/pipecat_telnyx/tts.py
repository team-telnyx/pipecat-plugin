"""Telnyx text-to-speech service implementation for Pipecat.

Provides real-time speech synthesis using Telnyx's WebSocket TTS API.
Supports multiple voices across Telnyx, AWS, Azure, ElevenLabs, and MiniMax
providers with streaming audio output.
"""

import asyncio
import base64
import io
import json
from typing import AsyncGenerator, Optional

from loguru import logger

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    StartFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.services.tts_service import TTSService
from pipecat.utils.time import time_now_iso8601

try:
    from websockets.asyncio.client import connect as websocket_connect
    from websockets.exceptions import ConnectionClosedError, ConnectionClosedOK
    from websockets.protocol import State
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error(
        "In order to use TelnyxTTSService, you need to `pip install pipecat-telnyx`."
    )
    raise Exception(f"Missing module: {e}")

from pipecat_telnyx.utils import (
    DEFAULT_CHANNELS,
    DEFAULT_SAMPLE_RATE,
    TTS_WS_URL,
    get_api_key,
)

# MP3 decode support — we try pydub first, then fall back to a minimal decoder
_mp3_decoder = None

try:
    from pydub import AudioSegment

    def _decode_mp3_pydub(mp3_bytes: bytes, sample_rate: int, channels: int) -> bytes:
        """Decode MP3 bytes to raw PCM using pydub."""
        seg = AudioSegment.from_mp3(io.BytesIO(mp3_bytes))
        seg = seg.set_frame_rate(sample_rate).set_channels(channels).set_sample_width(2)
        return seg.raw_data

    _mp3_decoder = _decode_mp3_pydub
    logger.debug("Using pydub for MP3 decoding")
except ImportError:
    pass

if _mp3_decoder is None:
    try:
        import miniaudio

        def _decode_mp3_miniaudio(mp3_bytes: bytes, sample_rate: int, channels: int) -> bytes:
            """Decode MP3 bytes to raw PCM using miniaudio."""
            decoded = miniaudio.decode(mp3_bytes, output_format=miniaudio.SampleFormat.SIGNED16,
                                       nchannels=channels, sample_rate=sample_rate)
            return bytes(decoded.samples)

        _mp3_decoder = _decode_mp3_miniaudio
        logger.debug("Using miniaudio for MP3 decoding")
    except ImportError:
        pass

if _mp3_decoder is None:
    try:
        import subprocess

        def _decode_mp3_ffmpeg(mp3_bytes: bytes, sample_rate: int, channels: int) -> bytes:
            """Decode MP3 bytes to raw PCM using ffmpeg subprocess."""
            proc = subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error",
                    "-i", "pipe:0",
                    "-f", "s16le",
                    "-ar", str(sample_rate),
                    "-ac", str(channels),
                    "pipe:1",
                ],
                input=mp3_bytes,
                capture_output=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"ffmpeg error: {proc.stderr.decode()}")
            return proc.stdout

        # Quick check that ffmpeg is available
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        _mp3_decoder = _decode_mp3_ffmpeg
        logger.debug("Using ffmpeg for MP3 decoding")
    except (ImportError, FileNotFoundError, subprocess.CalledProcessError):
        pass


def _decode_mp3(mp3_bytes: bytes, sample_rate: int, channels: int) -> bytes:
    """Decode MP3 bytes to raw 16-bit PCM.

    Tries pydub, miniaudio, then ffmpeg in order of preference.

    Args:
        mp3_bytes: Raw MP3 audio bytes.
        sample_rate: Target sample rate.
        channels: Target number of channels.

    Returns:
        Raw PCM audio bytes (16-bit signed, little-endian).

    Raises:
        RuntimeError: If no MP3 decoder is available.
    """
    if _mp3_decoder is None:
        raise RuntimeError(
            "No MP3 decoder available. Install one of: "
            "pydub (+ ffmpeg), miniaudio, or ensure ffmpeg is on PATH."
        )
    return _mp3_decoder(mp3_bytes, sample_rate, channels)


class TelnyxTTSService(TTSService):
    """Telnyx text-to-speech service.

    Provides real-time speech synthesis using Telnyx's WebSocket TTS API.
    Supports multiple voice providers and voices with streaming audio output.

    The service connects to the Telnyx TTS WebSocket, sends text messages,
    and receives base64-encoded MP3 audio chunks which are decoded to raw PCM.

    Args:
        api_key: Telnyx API key. Falls back to TELNYX_API_KEY env var.
        voice: Voice identifier (e.g., "Telnyx.NaturalHD.astra").
        sample_rate: Output audio sample rate in Hz. Defaults to 16000.
        **kwargs: Additional arguments passed to TTSService.

    Example::

        tts = TelnyxTTSService(
            api_key="KEY...",
            voice="Telnyx.NaturalHD.astra",
        )
    """

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        voice: str = "Telnyx.NaturalHD.astra",
        sample_rate: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(
            sample_rate=sample_rate or DEFAULT_SAMPLE_RATE,
            **kwargs,
        )

        self._api_key = get_api_key(api_key)
        self.set_voice(voice)
        self.set_model_name("telnyx-tts")

        self._websocket = None
        self._session_active = False

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate processing metrics."""
        return True

    async def set_voice(self, voice: str):
        """Set the TTS voice.

        Args:
            voice: Voice identifier string.
        """
        logger.info(f"Setting TTS voice to: [{voice}]")
        self._voice_id = voice

    async def start(self, frame: StartFrame):
        """Start the Telnyx TTS service.

        Args:
            frame: The start frame containing initialization parameters.
        """
        await super().start(frame)

    async def stop(self, frame: EndFrame):
        """Stop the Telnyx TTS service.

        Args:
            frame: The end frame.
        """
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        """Cancel the Telnyx TTS service.

        Args:
            frame: The cancel frame.
        """
        await super().cancel(frame)
        await self._disconnect()

    async def run_tts(self, text: str) -> AsyncGenerator[Frame, None]:
        """Generate speech from text using Telnyx's WebSocket TTS API.

        Connects to the Telnyx TTS WebSocket (if not already connected),
        sends an initialization frame and the text, then receives and decodes
        MP3 audio chunks into raw PCM frames.

        Args:
            text: The text to synthesize into speech.

        Yields:
            Frame: TTSStartedFrame, TTSAudioRawFrame(s), and TTSStoppedFrame.
        """
        logger.debug(f"{self}: Generating TTS [{text}]")

        try:
            await self.start_ttfb_metrics()
            await self.start_tts_usage_metrics(text)

            yield TTSStartedFrame()

            # Connect a fresh WebSocket for each TTS request
            # (Telnyx TTS WebSocket lifecycle: connect -> init -> text -> audio -> close)
            await self._connect()

            if not self._websocket:
                yield ErrorFrame(error=f"{self} failed to connect to Telnyx TTS")
                yield TTSStoppedFrame()
                return

            # Send initialization frame (single space)
            init_frame = json.dumps({"text": " "})
            await self._websocket.send(init_frame)
            logger.trace(f"{self}: Sent TTS init frame")

            # Send text frame
            text_frame = json.dumps({"text": text})
            await self._websocket.send(text_frame)
            logger.trace(f"{self}: Sent TTS text frame")

            # Send stop frame (empty text signals end of input)
            stop_frame = json.dumps({"text": ""})
            await self._websocket.send(stop_frame)
            logger.trace(f"{self}: Sent TTS stop frame")

            # Receive audio frames
            first_audio = True
            async for message in self._websocket:
                try:
                    data = json.loads(message)
                except json.JSONDecodeError:
                    logger.warning(f"{self} received non-JSON message")
                    continue

                if "error" in data:
                    error_msg = data.get("error", "Unknown TTS error")
                    logger.error(f"{self} server error: {error_msg}")
                    yield ErrorFrame(error=f"Telnyx TTS error: {error_msg}")
                    break

                audio_b64 = data.get("audio")
                if not audio_b64:
                    # Could be a status/metadata message
                    logger.trace(f"{self} received non-audio message: {data}")
                    continue

                if first_audio:
                    await self.stop_ttfb_metrics()
                    first_audio = False

                # Decode base64 MP3 to raw PCM
                try:
                    mp3_bytes = base64.b64decode(audio_b64)
                    pcm_bytes = _decode_mp3(
                        mp3_bytes,
                        sample_rate=self.sample_rate,
                        channels=DEFAULT_CHANNELS,
                    )

                    if pcm_bytes:
                        yield TTSAudioRawFrame(
                            audio=pcm_bytes,
                            sample_rate=self.sample_rate,
                            num_channels=DEFAULT_CHANNELS,
                        )
                except Exception as e:
                    logger.error(f"{self} error decoding audio: {e}")

            yield TTSStoppedFrame()

        except Exception as e:
            logger.error(f"{self} TTS error: {e}")
            yield ErrorFrame(error=f"Telnyx TTS error: {e}")
            yield TTSStoppedFrame()
        finally:
            await self._disconnect()

    async def _connect(self):
        """Connect to Telnyx TTS WebSocket."""
        try:
            if self._websocket:
                await self._disconnect()

            url = f"{TTS_WS_URL}?voice={self._voice_id}"
            headers = {"Authorization": f"Bearer {self._api_key}"}

            self._websocket = await websocket_connect(url, additional_headers=headers)
            logger.debug(f"{self}: Connected to Telnyx TTS (voice={self._voice_id})")
            await self._call_event_handler("on_connected")

        except Exception as e:
            logger.error(f"{self} TTS connection error: {e}")
            self._websocket = None
            await self._call_event_handler("on_connection_error", f"{e}")

    async def _disconnect(self):
        """Disconnect from Telnyx TTS WebSocket."""
        if self._websocket:
            logger.debug("Disconnecting from Telnyx TTS")
            try:
                await self._websocket.close()
            except Exception as e:
                logger.error(f"{self} TTS disconnect error: {e}")
            finally:
                self._websocket = None
                await self._call_event_handler("on_disconnected")
