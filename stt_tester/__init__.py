"""STT API Tester - Compare Speech-to-Text APIs from Azure, Google Cloud, and AWS."""

from .base import STTProvider, TranscriptionResult
from .comparison import ComparisonResult, compare_providers, format_comparison

__version__ = "0.1.0"
__all__ = [
    "STTProvider",
    "TranscriptionResult",
    "ComparisonResult",
    "compare_providers",
    "format_comparison",
]
