"""Compare transcription results across providers."""

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from .base import STTProvider, TranscriptionResult


@dataclass
class ComparisonResult:
    """Result from comparing a provider's transcription."""

    provider_name: str
    transcription: Optional[TranscriptionResult]
    latency_seconds: float
    error: Optional[str] = None

    @property
    def success(self) -> bool:
        return self.error is None and self.transcription is not None


@dataclass
class ComparisonReport:
    """Full comparison report across all providers."""

    audio_path: Path
    results: List[ComparisonResult] = field(default_factory=list)

    def add_result(self, result: ComparisonResult):
        self.results.append(result)

    @property
    def successful_results(self) -> List[ComparisonResult]:
        return [r for r in self.results if r.success]

    @property
    def failed_results(self) -> List[ComparisonResult]:
        return [r for r in self.results if not r.success]


def compare_providers(
    audio_path: Path,
    providers: List[STTProvider],
) -> ComparisonReport:
    """
    Run transcription on multiple providers and collect results.

    Args:
        audio_path: Path to the audio file to transcribe
        providers: List of STT providers to compare

    Returns:
        ComparisonReport with results from all providers
    """
    report = ComparisonReport(audio_path=audio_path)

    for provider in providers:
        if not provider.is_configured():
            report.add_result(
                ComparisonResult(
                    provider_name=provider.name,
                    transcription=None,
                    latency_seconds=0.0,
                    error=f"{provider.name} is not configured (missing credentials)",
                )
            )
            continue

        start_time = time.perf_counter()
        try:
            result = provider.transcribe_file(audio_path)
            latency = time.perf_counter() - start_time
            report.add_result(
                ComparisonResult(
                    provider_name=provider.name,
                    transcription=result,
                    latency_seconds=latency,
                )
            )
        except Exception as e:
            latency = time.perf_counter() - start_time
            report.add_result(
                ComparisonResult(
                    provider_name=provider.name,
                    transcription=None,
                    latency_seconds=latency,
                    error=str(e),
                )
            )

    return report


def format_comparison(report: ComparisonReport, use_rich: bool = True) -> str:
    """
    Format comparison results for display.

    Args:
        report: ComparisonReport to format
        use_rich: Whether to use rich formatting (colors, tables)

    Returns:
        Formatted string for display
    """
    if use_rich:
        return _format_rich(report)
    return _format_plain(report)


def _format_plain(report: ComparisonReport) -> str:
    """Format report as plain text."""
    lines = [
        f"STT Comparison Results",
        f"Audio: {report.audio_path}",
        "=" * 60,
    ]

    for result in report.results:
        lines.append(f"\n[{result.provider_name}]")
        if result.success:
            lines.append(f"  Text: {result.transcription.text}")
            if result.transcription.confidence is not None:
                lines.append(f"  Confidence: {result.transcription.confidence:.2%}")
            lines.append(f"  Latency: {result.latency_seconds:.2f}s")
        else:
            lines.append(f"  Error: {result.error}")

    return "\n".join(lines)


def _format_rich(report: ComparisonReport) -> str:
    """Format report using rich library."""
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from io import StringIO

    console = Console(file=StringIO(), force_terminal=True)

    # Create results table
    table = Table(title=f"STT Comparison: {report.audio_path.name}")
    table.add_column("Provider", style="cyan", no_wrap=True)
    table.add_column("Transcription", style="white")
    table.add_column("Confidence", justify="right", style="green")
    table.add_column("Latency", justify="right", style="yellow")
    table.add_column("Status", justify="center")

    for result in report.results:
        if result.success:
            confidence = (
                f"{result.transcription.confidence:.1%}"
                if result.transcription.confidence is not None
                else "N/A"
            )
            table.add_row(
                result.provider_name,
                result.transcription.text[:50] + "..."
                if len(result.transcription.text) > 50
                else result.transcription.text,
                confidence,
                f"{result.latency_seconds:.2f}s",
                "[green]✓[/green]",
            )
        else:
            table.add_row(
                result.provider_name,
                f"[red]{result.error[:40]}...[/red]"
                if len(result.error) > 40
                else f"[red]{result.error}[/red]",
                "-",
                f"{result.latency_seconds:.2f}s",
                "[red]✗[/red]",
            )

    console.print(table)

    # Print full transcriptions for successful results
    for result in report.successful_results:
        console.print(
            Panel(
                result.transcription.text,
                title=f"[cyan]{result.provider_name}[/cyan] Full Transcription",
                border_style="dim",
            )
        )

    return console.file.getvalue()


def print_comparison(report: ComparisonReport):
    """Print comparison results directly to console using rich."""
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel

    console = Console()

    # Create results table
    table = Table(title=f"STT Comparison: {report.audio_path.name}")
    table.add_column("Provider", style="cyan", no_wrap=True)
    table.add_column("Transcription", style="white", max_width=50)
    table.add_column("Confidence", justify="right", style="green")
    table.add_column("Latency", justify="right", style="yellow")
    table.add_column("Status", justify="center")

    for result in report.results:
        if result.success:
            confidence = (
                f"{result.transcription.confidence:.1%}"
                if result.transcription.confidence is not None
                else "N/A"
            )
            text = result.transcription.text
            display_text = text[:47] + "..." if len(text) > 50 else text
            table.add_row(
                result.provider_name,
                display_text,
                confidence,
                f"{result.latency_seconds:.2f}s",
                "[green]✓[/green]",
            )
        else:
            error = result.error
            display_error = error[:37] + "..." if len(error) > 40 else error
            table.add_row(
                result.provider_name,
                f"[red]{display_error}[/red]",
                "-",
                f"{result.latency_seconds:.2f}s",
                "[red]✗[/red]",
            )

    console.print(table)
    console.print()

    # Print full transcriptions for successful results
    for result in report.successful_results:
        console.print(
            Panel(
                result.transcription.text,
                title=f"[cyan]{result.provider_name}[/cyan] Full Transcription",
                border_style="dim",
            )
        )
