"""Abstract base class for STT providers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator, Optional
from pathlib import Path


@dataclass
class TranscriptionResult:
    """Result from a transcription operation."""

    text: str
    confidence: Optional[float] = None
    language: Optional[str] = None
    duration_seconds: Optional[float] = None

    def __str__(self) -> str:
        confidence_str = f" (confidence: {self.confidence:.2%})" if self.confidence else ""
        return f"{self.text}{confidence_str}"


class STTProvider(ABC):
    """Abstract base class for Speech-to-Text providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the provider name for identification."""
        pass

    @abstractmethod
    def transcribe_file(self, audio_path: Path) -> TranscriptionResult:
        """
        Transcribe an audio file.

        Args:
            audio_path: Path to the audio file (WAV, MP3, FLAC supported)

        Returns:
            TranscriptionResult with the transcribed text and metadata
        """
        pass

    @abstractmethod
    def transcribe_stream(self, audio_stream: Iterator[bytes]) -> Iterator[TranscriptionResult]:
        """
        Transcribe audio from a real-time stream.

        Args:
            audio_stream: Iterator yielding audio chunks

        Yields:
            TranscriptionResult objects as transcription progresses
        """
        pass

    def is_configured(self) -> bool:
        """
        Check if the provider is properly configured with credentials.

        Returns:
            True if credentials are available, False otherwise
        """
        return True
