"""Telnyx speech-to-text service implementation for Pipecat.

Provides real-time speech recognition using Telnyx's WebSocket STT API.
Supports multiple transcription engines (Telnyx, Google, Deepgram, Azure)
with streaming audio input and incremental transcription output.
"""

import asyncio
import json
from typing import AsyncGenerator, Optional

from loguru import logger

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InterimTranscriptionFrame,
    StartFrame,
    TranscriptionFrame,
)
from pipecat.services.stt_service import STTService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601

try:
    from websockets.asyncio.client import connect as websocket_connect
    from websockets.exceptions import ConnectionClosedError, ConnectionClosedOK
    from websockets.protocol import State
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error(
        "In order to use TelnyxSTTService, you need to `pip install pipecat-telnyx`."
    )
    raise Exception(f"Missing module: {e}")

from pipecat_telnyx.utils import (
    DEFAULT_CHANNELS,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_SAMPLE_WIDTH,
    STT_ENGINES,
    STT_WS_URL,
    create_wav_header,
    get_api_key,
)


class TelnyxSTTService(STTService):
    """Telnyx speech-to-text service.

    Provides real-time speech recognition using Telnyx's WebSocket STT API.
    Supports multiple transcription engines with configurable language settings.

    Args:
        api_key: Telnyx API key. Falls back to TELNYX_API_KEY env var.
        transcription_engine: STT engine to use. One of: telnyx, google, deepgram, azure.
        language: Language code for transcription (e.g., "en").
        sample_rate: Audio sample rate in Hz. Defaults to 16000.
        **kwargs: Additional arguments passed to STTService.

    Example::

        stt = TelnyxSTTService(
            api_key="KEY...",
            transcription_engine="telnyx",
            language="en",
        )
    """

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        transcription_engine: str = "telnyx",
        language: str = "en",
        sample_rate: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(sample_rate=sample_rate or DEFAULT_SAMPLE_RATE, **kwargs)

        self._api_key = get_api_key(api_key)

        if transcription_engine.lower() not in STT_ENGINES:
            raise ValueError(
                f"Unsupported transcription engine '{transcription_engine}'. "
                f"Must be one of: {', '.join(STT_ENGINES)}"
            )

        self._settings = {
            "transcription_engine": transcription_engine,
            "language": language,
        }
        self.set_model_name(f"telnyx-stt-{transcription_engine}")

        self._websocket = None
        self._receive_task: Optional[asyncio.Task] = None
        self._wav_header_sent = False

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate processing metrics."""
        return True

    async def set_language(self, language: Language):
        """Set the recognition language and reconnect.

        Args:
            language: The language to use for speech recognition.
        """
        logger.info(f"Switching STT language to: [{language}]")
        self._settings["language"] = (
            language.value if isinstance(language, Language) else language
        )
        await self._disconnect()
        await self._connect()

    async def start(self, frame: StartFrame):
        """Start the Telnyx STT service.

        Args:
            frame: The start frame containing initialization parameters.
        """
        await super().start(frame)
        await self._connect()

    async def stop(self, frame: EndFrame):
        """Stop the Telnyx STT service.

        Args:
            frame: The end frame.
        """
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        """Cancel the Telnyx STT service.

        Args:
            frame: The cancel frame.
        """
        await super().cancel(frame)
        await self._disconnect()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        """Send audio data to Telnyx for transcription.

        On the first call after connection, sends a WAV header before audio data.
        Subsequent calls send raw PCM audio bytes directly.

        Args:
            audio: Raw PCM audio bytes (16-bit, mono, 16kHz by default).

        Yields:
            Frame: None (transcription results arrive via WebSocket callbacks).
        """
        if not self._websocket:
            logger.warning("Telnyx STT WebSocket not connected, attempting reconnect")
            await self._connect()

        try:
            if not self._wav_header_sent:
                wav_header = create_wav_header(
                    sample_rate=self.sample_rate,
                    channels=DEFAULT_CHANNELS,
                    sample_width=DEFAULT_SAMPLE_WIDTH,
                )
                await self._websocket.send(wav_header)
                self._wav_header_sent = True
                logger.debug("Sent WAV header to Telnyx STT")

            await self._websocket.send(audio)
        except Exception as e:
            logger.error(f"{self} error sending audio: {e}")
            # Try to reconnect
            await self._disconnect()
            await self._connect()

        yield None

    async def _connect(self):
        """Connect to Telnyx STT WebSocket."""
        logger.debug("Connecting to Telnyx STT")

        try:
            engine = self._settings["transcription_engine"]
            language = self._settings["language"]

            url = (
                f"{STT_WS_URL}"
                f"?transcription_engine={engine}"
                f"&language={language}"
                f"&input_format=wav"
            )
            headers = {"Authorization": f"Bearer {self._api_key}"}

            self._websocket = await websocket_connect(url, additional_headers=headers)
            self._wav_header_sent = False

            if not self._receive_task:
                self._receive_task = asyncio.create_task(self._receive_messages())

            logger.debug(f"{self}: Connected to Telnyx STT (engine={engine}, language={language})")
            await self._call_event_handler("on_connected")

        except Exception as e:
            logger.error(f"{self} connection error: {e}")
            self._websocket = None
            await self._call_event_handler("on_connection_error", f"{e}")

    async def _disconnect(self):
        """Disconnect from Telnyx STT WebSocket."""
        if self._receive_task:
            self._receive_task.cancel()
            try:
                await self._receive_task
            except asyncio.CancelledError:
                pass
            self._receive_task = None

        if self._websocket:
            logger.debug("Disconnecting from Telnyx STT")
            try:
                await self._websocket.close()
            except Exception as e:
                logger.error(f"{self} disconnect error: {e}")
            finally:
                self._websocket = None
                self._wav_header_sent = False
                await self._call_event_handler("on_disconnected")

    async def _receive_messages(self):
        """Receive and process transcription messages from Telnyx STT."""
        try:
            async for message in self._websocket:
                try:
                    data = json.loads(message)
                except json.JSONDecodeError:
                    logger.warning(f"{self} received non-JSON message: {message[:100]}")
                    continue

                if "error" in data:
                    error_msg = data.get("error", "Unknown STT error")
                    logger.error(f"{self} server error: {error_msg}")
                    await self.push_error(error_msg=f"Telnyx STT error: {error_msg}")
                    continue

                transcript = data.get("transcript", "").strip()
                if not transcript:
                    continue

                is_final = data.get("is_final", False)
                confidence = data.get("confidence", 0.0)

                logger.trace(
                    f"{self} transcript: '{transcript}' "
                    f"(final={is_final}, confidence={confidence:.2f})"
                )

                if is_final:
                    await self.push_frame(
                        TranscriptionFrame(
                            transcript,
                            self._user_id,
                            time_now_iso8601(),
                        )
                    )
                    await self.stop_processing_metrics()
                else:
                    await self.push_frame(
                        InterimTranscriptionFrame(
                            transcript,
                            self._user_id,
                            time_now_iso8601(),
                        )
                    )

        except ConnectionClosedOK:
            logger.debug(f"{self} WebSocket closed normally")
        except ConnectionClosedError as e:
            logger.warning(f"{self} WebSocket closed with error: {e}")
            # Attempt reconnection
            await self._connect()
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"{self} receive error: {e}")
