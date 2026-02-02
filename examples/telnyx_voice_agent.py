"""Example: Voice agent using Telnyx STT + TTS with OpenAI LLM.

This example demonstrates a simple voice agent that:
1. Listens to audio input via Telnyx STT
2. Processes user speech with OpenAI's GPT-4o
3. Responds with synthesized speech via Telnyx TTS

Requirements:
    pip install pipecat-telnyx pipecat-ai[openai,daily,silero]

Environment variables:
    TELNYX_API_KEY - Your Telnyx API key
    OPENAI_API_KEY - Your OpenAI API key
    DAILY_API_KEY  - Your Daily.co API key (for WebRTC transport)
"""

import asyncio
import os
import sys

from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.services.daily import DailyParams, DailyTransport

from pipecat_telnyx import TelnyxSTTService, TelnyxTTSService

logger.remove(0)
logger.add(sys.stderr, level="DEBUG")


async def main():
    # --- Transport (Daily.co WebRTC) ---
    transport = DailyTransport(
        room_url=os.getenv("DAILY_ROOM_URL", ""),
        token=os.getenv("DAILY_ROOM_TOKEN", ""),
        bot_name="Telnyx Voice Agent",
        params=DailyParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_enabled=True,
            vad_analyzer=SileroVADAnalyzer(),
        ),
    )

    # --- Telnyx STT ---
    stt = TelnyxSTTService(
        api_key=os.getenv("TELNYX_API_KEY"),
        transcription_engine="telnyx",  # or "google", "deepgram", "azure"
        language="en",
    )

    # --- OpenAI LLM ---
    llm = OpenAILLMService(
        api_key=os.getenv("OPENAI_API_KEY"),
        model="gpt-4o",
    )

    # --- Telnyx TTS ---
    tts = TelnyxTTSService(
        api_key=os.getenv("TELNYX_API_KEY"),
        voice="Telnyx.NaturalHD.astra",
    )

    # --- Pipeline ---
    pipeline = Pipeline(
        [
            transport.input(),   # Audio from user
            stt,                 # Speech-to-text
            llm,                 # Language model
            tts,                 # Text-to-speech
            transport.output(),  # Audio to user
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            allow_interruptions=True,
            enable_metrics=True,
        ),
    )

    # --- Run ---
    runner = PipelineRunner()

    @transport.event_handler("on_first_participant_joined")
    async def on_first_participant_joined(transport, participant):
        # Greet when someone joins
        from pipecat.frames.frames import LLMMessagesFrame

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful voice assistant powered by Telnyx. "
                    "Keep your responses concise and conversational."
                ),
            },
            {"role": "user", "content": "Say hello and introduce yourself briefly."},
        ]
        await task.queue_frames([LLMMessagesFrame(messages)])

    @transport.event_handler("on_participant_left")
    async def on_participant_left(transport, participant, reason):
        await task.queue_frame(EndFrame())

    await runner.run(task)


if __name__ == "__main__":
    asyncio.run(main())
