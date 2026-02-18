"""Azure Speech Services STT provider."""

import os
from pathlib import Path
from typing import Iterator, Optional

from ..base import STTProvider, TranscriptionResult


class AzureSTTProvider(STTProvider):
    """Azure Cognitive Services Speech-to-Text provider."""

    def __init__(
        self,
        speech_key: Optional[str] = None,
        speech_region: Optional[str] = None,
        language: str = "en-US",
    ):
        """
        Initialize Azure STT provider.

        Args:
            speech_key: Azure Speech service key (or AZURE_SPEECH_KEY env var)
            speech_region: Azure region (or AZURE_SPEECH_REGION env var)
            language: Language code for recognition
        """
        self.speech_key = speech_key or os.getenv("AZURE_SPEECH_KEY")
        self.speech_region = speech_region or os.getenv("AZURE_SPEECH_REGION")
        self.language = language
        self._speech_config = None

    @property
    def name(self) -> str:
        return "Azure"

    def is_configured(self) -> bool:
        return bool(self.speech_key and self.speech_region)

    def _get_speech_config(self):
        """Get or create Azure speech configuration."""
        if self._speech_config is None:
            import azure.cognitiveservices.speech as speechsdk

            self._speech_config = speechsdk.SpeechConfig(
                subscription=self.speech_key,
                region=self.speech_region,
            )
            self._speech_config.speech_recognition_language = self.language
        return self._speech_config

    def transcribe_file(self, audio_path: Path) -> TranscriptionResult:
        """
        Transcribe an audio file using Azure Speech Services.

        Args:
            audio_path: Path to the audio file

        Returns:
            TranscriptionResult with transcribed text
        """
        import azure.cognitiveservices.speech as speechsdk

        speech_config = self._get_speech_config()
        audio_config = speechsdk.audio.AudioConfig(filename=str(audio_path))

        recognizer = speechsdk.SpeechRecognizer(
            speech_config=speech_config,
            audio_config=audio_config,
        )

        result = recognizer.recognize_once()

        if result.reason == speechsdk.ResultReason.RecognizedSpeech:
            # Azure doesn't provide confidence in basic recognition
            # Use detailed results for confidence if needed
            return TranscriptionResult(
                text=result.text,
                confidence=None,
                language=self.language,
            )
        elif result.reason == speechsdk.ResultReason.NoMatch:
            return TranscriptionResult(
                text="",
                confidence=0.0,
                language=self.language,
            )
        else:
            cancellation = result.cancellation_details
            raise RuntimeError(
                f"Azure STT failed: {cancellation.reason} - {cancellation.error_details}"
            )

    def transcribe_stream(self, audio_stream: Iterator[bytes]) -> Iterator[TranscriptionResult]:
        """
        Transcribe audio from a real-time stream using Azure.

        Args:
            audio_stream: Iterator yielding audio chunks

        Yields:
            TranscriptionResult objects as transcription progresses
        """
        import azure.cognitiveservices.speech as speechsdk
        import queue
        import threading

        speech_config = self._get_speech_config()

        # Create a push stream for feeding audio data
        push_stream = speechsdk.audio.PushAudioInputStream()
        audio_config = speechsdk.audio.AudioConfig(stream=push_stream)

        recognizer = speechsdk.SpeechRecognizer(
            speech_config=speech_config,
            audio_config=audio_config,
        )

        results_queue = queue.Queue()
        done = threading.Event()

        def on_recognized(evt):
            if evt.result.reason == speechsdk.ResultReason.RecognizedSpeech:
                results_queue.put(
                    TranscriptionResult(
                        text=evt.result.text,
                        language=self.language,
                    )
                )

        def on_canceled(evt):
            done.set()

        def on_session_stopped(evt):
            done.set()

        recognizer.recognized.connect(on_recognized)
        recognizer.canceled.connect(on_canceled)
        recognizer.session_stopped.connect(on_session_stopped)

        recognizer.start_continuous_recognition()

        # Feed audio data in a separate thread
        def feed_audio():
            for chunk in audio_stream:
                push_stream.write(chunk)
            push_stream.close()

        feed_thread = threading.Thread(target=feed_audio)
        feed_thread.start()

        # Yield results as they arrive
        while not done.is_set() or not results_queue.empty():
            try:
                result = results_queue.get(timeout=0.1)
                yield result
            except queue.Empty:
                continue

        recognizer.stop_continuous_recognition()
        feed_thread.join()
