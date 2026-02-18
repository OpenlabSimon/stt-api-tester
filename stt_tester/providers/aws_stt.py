"""AWS Transcribe STT provider."""

import os
import time
import uuid
from pathlib import Path
from typing import Iterator, Optional

from ..base import STTProvider, TranscriptionResult
from ..audio import read_audio_file


class AWSSTTProvider(STTProvider):
    """AWS Transcribe Speech-to-Text provider."""

    def __init__(
        self,
        access_key_id: Optional[str] = None,
        secret_access_key: Optional[str] = None,
        region: Optional[str] = None,
        language: str = "en-US",
    ):
        """
        Initialize AWS Transcribe provider.

        Args:
            access_key_id: AWS access key ID (or AWS_ACCESS_KEY_ID env var)
            secret_access_key: AWS secret access key (or AWS_SECRET_ACCESS_KEY env var)
            region: AWS region (or AWS_REGION env var)
            language: Language code for recognition
        """
        self.access_key_id = access_key_id or os.getenv("AWS_ACCESS_KEY_ID")
        self.secret_access_key = secret_access_key or os.getenv("AWS_SECRET_ACCESS_KEY")
        self.region = region or os.getenv("AWS_REGION", "us-east-1")
        self.language = language
        self._transcribe_client = None
        self._s3_client = None

    @property
    def name(self) -> str:
        return "AWS"

    def is_configured(self) -> bool:
        return bool(self.access_key_id and self.secret_access_key)

    def _get_transcribe_client(self):
        """Get or create AWS Transcribe client."""
        if self._transcribe_client is None:
            import boto3

            self._transcribe_client = boto3.client(
                "transcribe",
                aws_access_key_id=self.access_key_id,
                aws_secret_access_key=self.secret_access_key,
                region_name=self.region,
            )
        return self._transcribe_client

    def _get_s3_client(self):
        """Get or create AWS S3 client."""
        if self._s3_client is None:
            import boto3

            self._s3_client = boto3.client(
                "s3",
                aws_access_key_id=self.access_key_id,
                aws_secret_access_key=self.secret_access_key,
                region_name=self.region,
            )
        return self._s3_client

    def _get_media_format(self, audio_path: Path) -> str:
        """Get AWS media format string for audio file."""
        suffix = audio_path.suffix.lower()
        format_map = {
            ".wav": "wav",
            ".mp3": "mp3",
            ".flac": "flac",
            ".ogg": "ogg",
        }
        return format_map.get(suffix, "wav")

    def transcribe_file(self, audio_path: Path) -> TranscriptionResult:
        """
        Transcribe an audio file using AWS Transcribe.

        Note: AWS Transcribe requires the audio file to be in S3.
        This implementation uploads to S3, transcribes, and cleans up.

        For local-only transcription, consider using amazon-transcribe-streaming-sdk
        for streaming transcription instead.

        Args:
            audio_path: Path to the audio file

        Returns:
            TranscriptionResult with transcribed text
        """
        import boto3
        import json

        transcribe = self._get_transcribe_client()
        s3 = self._get_s3_client()

        # Generate unique job name
        job_name = f"stt-test-{uuid.uuid4().hex[:8]}"
        bucket_name = f"stt-tester-temp-{self.region}"

        # Check if bucket exists, create if not
        try:
            s3.head_bucket(Bucket=bucket_name)
        except Exception:
            try:
                if self.region == "us-east-1":
                    s3.create_bucket(Bucket=bucket_name)
                else:
                    s3.create_bucket(
                        Bucket=bucket_name,
                        CreateBucketConfiguration={"LocationConstraint": self.region},
                    )
            except s3.exceptions.BucketAlreadyOwnedByYou:
                pass

        # Upload audio file to S3
        s3_key = f"audio/{job_name}/{audio_path.name}"
        s3.upload_file(str(audio_path), bucket_name, s3_key)

        try:
            # Start transcription job
            transcribe.start_transcription_job(
                TranscriptionJobName=job_name,
                Media={"MediaFileUri": f"s3://{bucket_name}/{s3_key}"},
                MediaFormat=self._get_media_format(audio_path),
                LanguageCode=self.language,
            )

            # Wait for job completion
            while True:
                status = transcribe.get_transcription_job(TranscriptionJobName=job_name)
                job_status = status["TranscriptionJob"]["TranscriptionJobStatus"]

                if job_status == "COMPLETED":
                    break
                elif job_status == "FAILED":
                    reason = status["TranscriptionJob"].get("FailureReason", "Unknown error")
                    raise RuntimeError(f"AWS Transcribe failed: {reason}")

                time.sleep(1)

            # Get transcript
            transcript_uri = status["TranscriptionJob"]["Transcript"]["TranscriptFileUri"]

            # Download and parse transcript
            import urllib.request

            with urllib.request.urlopen(transcript_uri) as response:
                transcript_data = json.loads(response.read().decode("utf-8"))

            transcript_text = transcript_data["results"]["transcripts"][0]["transcript"]

            # Calculate average confidence from items
            items = transcript_data["results"].get("items", [])
            confidences = [
                float(item["alternatives"][0]["confidence"])
                for item in items
                if "alternatives" in item
                and item["alternatives"]
                and "confidence" in item["alternatives"][0]
            ]
            avg_confidence = sum(confidences) / len(confidences) if confidences else None

            return TranscriptionResult(
                text=transcript_text,
                confidence=avg_confidence,
                language=self.language,
            )

        finally:
            # Clean up S3 object
            try:
                s3.delete_object(Bucket=bucket_name, Key=s3_key)
            except Exception:
                pass

            # Clean up transcription job
            try:
                transcribe.delete_transcription_job(TranscriptionJobName=job_name)
            except Exception:
                pass

    def transcribe_stream(self, audio_stream: Iterator[bytes]) -> Iterator[TranscriptionResult]:
        """
        Transcribe audio from a real-time stream using AWS Transcribe Streaming.

        Args:
            audio_stream: Iterator yielding audio chunks

        Yields:
            TranscriptionResult objects as transcription progresses
        """
        # AWS Transcribe Streaming requires amazon-transcribe-streaming-sdk
        # This is a simplified implementation using the SDK
        try:
            from amazon_transcribe.client import TranscribeStreamingClient
            from amazon_transcribe.handlers import TranscriptResultStreamHandler
            from amazon_transcribe.model import TranscriptEvent
            import asyncio
        except ImportError:
            raise ImportError(
                "AWS streaming transcription requires amazon-transcribe. "
                "Install with: pip install amazon-transcribe"
            )

        results = []

        class MyEventHandler(TranscriptResultStreamHandler):
            async def handle_transcript_event(self, transcript_event: TranscriptEvent):
                results_list = transcript_event.transcript.results
                for result in results_list:
                    if not result.is_partial:
                        for alt in result.alternatives:
                            results.append(
                                TranscriptionResult(
                                    text=alt.transcript,
                                    language=self.language,
                                )
                            )

        async def stream_transcribe():
            client = TranscribeStreamingClient(region=self.region)
            stream = await client.start_stream_transcription(
                language_code=self.language,
                media_sample_rate_hz=16000,
                media_encoding="pcm",
            )

            async def write_chunks():
                async for chunk in audio_stream:
                    await stream.input_stream.send_audio_event(audio_chunk=chunk)
                await stream.input_stream.end_stream()

            handler = MyEventHandler(stream.output_stream)
            await asyncio.gather(write_chunks(), handler.handle_events())

        asyncio.run(stream_transcribe())

        for result in results:
            yield result
