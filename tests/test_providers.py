"""Tests for STT providers."""

import pytest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

from stt_tester.base import STTProvider, TranscriptionResult
from stt_tester.providers import AzureSTTProvider, GoogleSTTProvider, AWSSTTProvider
from stt_tester.comparison import compare_providers, ComparisonResult


class TestTranscriptionResult:
    def test_str_with_confidence(self):
        result = TranscriptionResult(text="Hello world", confidence=0.95)
        assert "Hello world" in str(result)
        assert "95" in str(result)

    def test_str_without_confidence(self):
        result = TranscriptionResult(text="Hello world")
        assert str(result) == "Hello world"


class TestAzureSTTProvider:
    def test_name(self):
        provider = AzureSTTProvider()
        assert provider.name == "Azure"

    def test_not_configured_without_credentials(self):
        with patch.dict("os.environ", {}, clear=True):
            provider = AzureSTTProvider()
            # Note: This checks the env vars passed in constructor
            provider.speech_key = None
            provider.speech_region = None
            assert not provider.is_configured()

    def test_configured_with_credentials(self):
        provider = AzureSTTProvider(
            speech_key="test_key",
            speech_region="eastus",
        )
        assert provider.is_configured()


class TestGoogleSTTProvider:
    def test_name(self):
        provider = GoogleSTTProvider()
        assert provider.name == "Google"

    def test_not_configured_without_credentials(self):
        provider = GoogleSTTProvider(credentials_path="/nonexistent/path.json")
        assert not provider.is_configured()


class TestAWSSTTProvider:
    def test_name(self):
        provider = AWSSTTProvider()
        assert provider.name == "AWS"

    def test_not_configured_without_credentials(self):
        provider = AWSSTTProvider()
        provider.access_key_id = None
        provider.secret_access_key = None
        assert not provider.is_configured()

    def test_configured_with_credentials(self):
        provider = AWSSTTProvider(
            access_key_id="test_key",
            secret_access_key="test_secret",
        )
        assert provider.is_configured()


class TestCompareProviders:
    def test_compare_with_unconfigured_provider(self, tmp_path):
        # Create a dummy audio file
        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"dummy audio data")

        # Create a mock unconfigured provider
        provider = Mock(spec=STTProvider)
        provider.name = "MockProvider"
        provider.is_configured.return_value = False

        report = compare_providers(audio_file, [provider])

        assert len(report.results) == 1
        assert report.results[0].provider_name == "MockProvider"
        assert report.results[0].error is not None
        assert "not configured" in report.results[0].error.lower()

    def test_compare_with_successful_provider(self, tmp_path):
        # Create a dummy audio file
        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"dummy audio data")

        # Create a mock configured provider
        provider = Mock(spec=STTProvider)
        provider.name = "MockProvider"
        provider.is_configured.return_value = True
        provider.transcribe_file.return_value = TranscriptionResult(
            text="Hello world",
            confidence=0.95,
        )

        report = compare_providers(audio_file, [provider])

        assert len(report.results) == 1
        result = report.results[0]
        assert result.provider_name == "MockProvider"
        assert result.success
        assert result.transcription.text == "Hello world"
        assert result.latency_seconds > 0

    def test_compare_with_failing_provider(self, tmp_path):
        # Create a dummy audio file
        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"dummy audio data")

        # Create a mock provider that raises an exception
        provider = Mock(spec=STTProvider)
        provider.name = "MockProvider"
        provider.is_configured.return_value = True
        provider.transcribe_file.side_effect = RuntimeError("API error")

        report = compare_providers(audio_file, [provider])

        assert len(report.results) == 1
        result = report.results[0]
        assert result.provider_name == "MockProvider"
        assert not result.success
        assert "API error" in result.error


class TestComparisonResult:
    def test_success_property(self):
        result = ComparisonResult(
            provider_name="Test",
            transcription=TranscriptionResult(text="Hello"),
            latency_seconds=1.0,
        )
        assert result.success

    def test_failure_property_with_error(self):
        result = ComparisonResult(
            provider_name="Test",
            transcription=None,
            latency_seconds=1.0,
            error="Some error",
        )
        assert not result.success

    def test_failure_property_without_transcription(self):
        result = ComparisonResult(
            provider_name="Test",
            transcription=None,
            latency_seconds=1.0,
        )
        assert not result.success
