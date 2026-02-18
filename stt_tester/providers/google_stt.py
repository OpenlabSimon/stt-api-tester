"""Google Cloud Speech-to-Text provider."""

import os
from pathlib import Path
from typing import Iterator, Optional

from ..base import STTProvider, TranscriptionResult
from ..audio import get_audio_info, read_audio_file


class GoogleSTTProvider(STTProvider):
    """Google Cloud Speech-to-Text provider."""

    def __init__(
        self,
        credentials_path: Optional[str] = None,
        language: str = "en-US",
    ):
        """
        Initialize Google STT provider.

        Args:
            credentials_path: Path to service account JSON (or GOOGLE_APPLICATION_CREDENTIALS env var)
            language: Language code for recognition
        """
        self.credentials_path = credentials_path or os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
        self.language = language
        self._client = None

        # Set credentials env var if provided
        if self.credentials_path:
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = self.credentials_path

    @property
    def name(self) -> str:
        return "Google"

    def is_configured(self) -> bool:
        return bool(self.credentials_path and Path(self.credentials_path).exists())

    def _get_client(self):
        """Get or create Google Speech client."""
        if self._client is None:
            from google.cloud import speech

            self._client = speech.SpeechClient()
        return self._client

    def _get_encoding(self, audio_path: Path):
        """Get Google encoding enum for audio format."""
        from google.cloud import speech

        suffix = audio_path.suffix.lower()
        encoding_map = {
            ".wav": speech.RecognitionConfig.AudioEncoding.LINEAR16,
            ".flac": speech.RecognitionConfig.AudioEncoding.FLAC,
            ".mp3": speech.RecognitionConfig.AudioEncoding.MP3,
        }
        return encoding_map.get(suffix, speech.RecognitionConfig.AudioEncoding.ENCODING_UNSPECIFIED)

    def transcribe_file(self, audio_path: Path) -> TranscriptionResult:
        """
        Transcribe an audio file using Google Cloud Speech-to-Text.

        Args:
            audio_path: Path to the audio file

        Returns:
            TranscriptionResult with transcribed text
        """
        from google.cloud import speech

        client = self._get_client()

        audio_content = read_audio_file(audio_path)
        audio = speech.RecognitionAudio(content=audio_content)

        # Get audio info for sample rate
        audio_info = get_audio_info(audio_path)
        sample_rate = audio_info.get("sample_rate", 16000)

        config = speech.RecognitionConfig(
            encoding=self._get_encoding(audio_path),
            sample_rate_hertz=sample_rate,
            language_code=self.language,
            enable_automatic_punctuation=True,
        )

        response = client.recognize(config=config, audio=audio)

        if not response.results:
            return TranscriptionResult(text="", confidence=0.0, language=self.language)

        # Combine all results
        texts = []
        confidences = []

        for result in response.results:
            alternative = result.alternatives[0]
            texts.append(alternative.transcript)
            if alternative.confidence:
                confidences.append(alternative.confidence)

        avg_confidence = sum(confidences) / len(confidences) if confidences else None

        return TranscriptionResult(
            text=" ".join(texts),
            confidence=avg_confidence,
            language=self.language,
        )

    def transcribe_stream(self, audio_stream: Iterator[bytes]) -> Iterator[TranscriptionResult]:
        """
        Transcribe audio from a real-time stream using Google.

        Args:
            audio_stream: Iterator yielding audio chunks

        Yields:
            TranscriptionResult objects as transcription progresses
        """
        from google.cloud import speech

        client = self._get_client()

        config = speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=16000,
            language_code=self.language,
            enable_automatic_punctuation=True,
        )

        streaming_config = speech.StreamingRecognitionConfig(
            config=config,
            interim_results=True,
        )

        def request_generator():
            yield speech.StreamingRecognizeRequest(streaming_config=streaming_config)
            for chunk in audio_stream:
                yield speech.StreamingRecognizeRequest(audio_content=chunk)

        responses = client.streaming_recognize(requests=request_generator())

        for response in responses:
            for result in response.results:
                if result.is_final:
                    alternative = result.alternatives[0]
                    yield TranscriptionResult(
                        text=alternative.transcript,
                        confidence=alternative.confidence if alternative.confidence else None,
                        language=self.language,
                    )
