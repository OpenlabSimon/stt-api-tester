"""Audio file handling and streaming utilities."""

import wave
from pathlib import Path
from typing import Iterator, Optional
import io


def get_audio_info(audio_path: Path) -> dict:
    """
    Get information about an audio file.

    Args:
        audio_path: Path to the audio file

    Returns:
        Dictionary with audio properties (channels, sample_rate, sample_width, duration)
    """
    suffix = audio_path.suffix.lower()

    if suffix == ".wav":
        with wave.open(str(audio_path), "rb") as wf:
            return {
                "channels": wf.getnchannels(),
                "sample_rate": wf.getframerate(),
                "sample_width": wf.getsampwidth(),
                "n_frames": wf.getnframes(),
                "duration": wf.getnframes() / wf.getframerate(),
                "format": "wav",
            }
    elif suffix == ".mp3":
        # For MP3, we'd need additional libraries like pydub or mutagen
        # Return basic info indicating it's an MP3
        return {"format": "mp3"}
    elif suffix == ".flac":
        return {"format": "flac"}
    else:
        return {"format": suffix.lstrip(".")}


def read_audio_file(audio_path: Path) -> bytes:
    """
    Read audio file contents.

    Args:
        audio_path: Path to the audio file

    Returns:
        Raw audio bytes
    """
    with open(audio_path, "rb") as f:
        return f.read()


def read_wav_chunks(audio_path: Path, chunk_size: int = 3200) -> Iterator[bytes]:
    """
    Read WAV file in chunks for streaming.

    Args:
        audio_path: Path to WAV file
        chunk_size: Size of each chunk in bytes

    Yields:
        Audio data chunks
    """
    with wave.open(str(audio_path), "rb") as wf:
        while True:
            data = wf.readframes(chunk_size // wf.getsampwidth())
            if not data:
                break
            yield data


class MicrophoneStream:
    """
    Real-time microphone audio capture using PyAudio.

    Usage:
        with MicrophoneStream() as stream:
            for chunk in stream:
                # Process audio chunk
                pass
    """

    def __init__(
        self,
        rate: int = 16000,
        chunk_size: int = 1600,
        channels: int = 1,
        sample_width: int = 2,
    ):
        """
        Initialize microphone stream.

        Args:
            rate: Sample rate in Hz
            chunk_size: Number of frames per chunk
            channels: Number of audio channels
            sample_width: Sample width in bytes (2 = 16-bit)
        """
        self.rate = rate
        self.chunk_size = chunk_size
        self.channels = channels
        self.sample_width = sample_width
        self._pyaudio = None
        self._stream = None
        self._closed = True

    def __enter__(self) -> "MicrophoneStream":
        import pyaudio

        self._pyaudio = pyaudio.PyAudio()

        # Map sample width to pyaudio format
        format_map = {
            1: pyaudio.paInt8,
            2: pyaudio.paInt16,
            4: pyaudio.paInt32,
        }

        self._stream = self._pyaudio.open(
            format=format_map.get(self.sample_width, pyaudio.paInt16),
            channels=self.channels,
            rate=self.rate,
            input=True,
            frames_per_buffer=self.chunk_size,
        )
        self._closed = False
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def __iter__(self) -> Iterator[bytes]:
        return self

    def __next__(self) -> bytes:
        if self._closed:
            raise StopIteration
        try:
            data = self._stream.read(self.chunk_size, exception_on_overflow=False)
            return data
        except Exception:
            self.close()
            raise StopIteration

    def close(self):
        """Close the microphone stream."""
        if not self._closed:
            self._closed = True
            if self._stream:
                self._stream.stop_stream()
                self._stream.close()
            if self._pyaudio:
                self._pyaudio.terminate()


def convert_to_wav(
    audio_path: Path,
    target_sample_rate: int = 16000,
    target_channels: int = 1,
) -> bytes:
    """
    Convert audio file to WAV format suitable for STT APIs.

    Args:
        audio_path: Path to source audio file
        target_sample_rate: Target sample rate
        target_channels: Target number of channels

    Returns:
        WAV audio data as bytes
    """
    # For full conversion support, you'd use pydub or ffmpeg
    # This is a basic implementation for WAV files
    suffix = audio_path.suffix.lower()

    if suffix == ".wav":
        # For WAV, we can use the standard library
        with wave.open(str(audio_path), "rb") as wf:
            # If format matches, return as-is
            if wf.getframerate() == target_sample_rate and wf.getnchannels() == target_channels:
                return read_audio_file(audio_path)

    # For other formats or conversions, return original file
    # In production, use pydub or ffmpeg for proper conversion
    return read_audio_file(audio_path)
