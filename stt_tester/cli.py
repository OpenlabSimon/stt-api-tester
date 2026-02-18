"""Command-line interface for STT API Tester."""

import sys
from pathlib import Path
from typing import List, Optional

import click
from dotenv import load_dotenv
from rich.console import Console

from .base import STTProvider
from .comparison import compare_providers, print_comparison
from .providers import AzureSTTProvider, GoogleSTTProvider, AWSSTTProvider

# Load environment variables from .env file
load_dotenv()

console = Console()

PROVIDERS = {
    "azure": AzureSTTProvider,
    "google": GoogleSTTProvider,
    "aws": AWSSTTProvider,
}


def get_providers(provider_names: Optional[List[str]] = None) -> List[STTProvider]:
    """
    Get provider instances by name.

    Args:
        provider_names: List of provider names, or None for all

    Returns:
        List of STTProvider instances
    """
    if provider_names is None:
        provider_names = list(PROVIDERS.keys())

    providers = []
    for name in provider_names:
        name_lower = name.lower()
        if name_lower in PROVIDERS:
            providers.append(PROVIDERS[name_lower]())
        else:
            console.print(f"[yellow]Warning: Unknown provider '{name}', skipping[/yellow]")

    return providers


@click.group()
@click.version_option(version="0.1.0")
def main():
    """STT API Tester - Compare Speech-to-Text APIs from Azure, Google, and AWS."""
    pass


@main.command()
@click.argument("audio_path", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--providers",
    "-p",
    "provider_names",
    help="Comma-separated list of providers (azure,google,aws)",
    default=None,
)
@click.option(
    "--language",
    "-l",
    default="en-US",
    help="Language code for recognition",
)
def file(audio_path: Path, provider_names: Optional[str], language: str):
    """Transcribe an audio file using specified providers."""
    providers_list = provider_names.split(",") if provider_names else None
    providers = get_providers(providers_list)

    if not providers:
        console.print("[red]No valid providers specified[/red]")
        sys.exit(1)

    console.print(f"[cyan]Transcribing:[/cyan] {audio_path}")
    console.print(f"[cyan]Providers:[/cyan] {', '.join(p.name for p in providers)}")
    console.print()

    for provider in providers:
        if not provider.is_configured():
            console.print(f"[yellow]{provider.name}:[/yellow] Not configured (missing credentials)")
            continue

        console.print(f"[cyan]{provider.name}:[/cyan] Transcribing...")
        try:
            result = provider.transcribe_file(audio_path)
            console.print(f"[green]{provider.name}:[/green] {result.text}")
            if result.confidence is not None:
                console.print(f"  Confidence: {result.confidence:.1%}")
        except Exception as e:
            console.print(f"[red]{provider.name}:[/red] Error - {e}")


@main.command()
@click.argument("audio_path", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--language",
    "-l",
    default="en-US",
    help="Language code for recognition",
)
def compare(audio_path: Path, language: str):
    """Compare transcription results across all configured providers."""
    providers = get_providers()

    configured_providers = [p for p in providers if p.is_configured()]

    if not configured_providers:
        console.print("[red]No providers are configured. Check your .env file.[/red]")
        console.print("\nRequired environment variables:")
        console.print("  Azure: AZURE_SPEECH_KEY, AZURE_SPEECH_REGION")
        console.print("  Google: GOOGLE_APPLICATION_CREDENTIALS")
        console.print("  AWS: AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_REGION")
        sys.exit(1)

    console.print(f"[cyan]Comparing providers:[/cyan] {', '.join(p.name for p in configured_providers)}")
    console.print(f"[cyan]Audio file:[/cyan] {audio_path}")
    console.print()

    with console.status("[bold green]Running transcriptions..."):
        report = compare_providers(audio_path, configured_providers)

    print_comparison(report)


@main.command()
@click.option(
    "--providers",
    "-p",
    "provider_names",
    help="Comma-separated list of providers (azure,google,aws)",
    default=None,
)
@click.option(
    "--language",
    "-l",
    default="en-US",
    help="Language code for recognition",
)
@click.option(
    "--duration",
    "-d",
    default=10,
    help="Recording duration in seconds (0 for continuous)",
)
def stream(provider_names: Optional[str], language: str, duration: int):
    """Stream audio from microphone and transcribe in real-time."""
    from .audio import MicrophoneStream

    providers_list = provider_names.split(",") if provider_names else ["azure"]
    providers = get_providers(providers_list)

    if not providers:
        console.print("[red]No valid providers specified[/red]")
        sys.exit(1)

    provider = providers[0]  # Use first provider for streaming

    if not provider.is_configured():
        console.print(f"[red]{provider.name} is not configured[/red]")
        sys.exit(1)

    console.print(f"[cyan]Provider:[/cyan] {provider.name}")
    console.print(f"[cyan]Duration:[/cyan] {duration}s" if duration > 0 else "[cyan]Mode:[/cyan] Continuous (Ctrl+C to stop)")
    console.print()
    console.print("[yellow]Starting microphone capture...[/yellow]")

    try:
        with MicrophoneStream() as mic_stream:
            if duration > 0:
                # Collect audio for specified duration
                import time

                chunks = []
                start_time = time.time()
                for chunk in mic_stream:
                    chunks.append(chunk)
                    if time.time() - start_time >= duration:
                        break

                console.print(f"[green]Captured {len(chunks)} audio chunks[/green]")
                console.print("[yellow]Transcribing...[/yellow]")

                for result in provider.transcribe_stream(iter(chunks)):
                    console.print(f"[green]{result.text}[/green]")
            else:
                # Continuous mode
                console.print("[yellow]Listening... (Ctrl+C to stop)[/yellow]")
                for result in provider.transcribe_stream(mic_stream):
                    console.print(f"[green]{result.text}[/green]")

    except KeyboardInterrupt:
        console.print("\n[yellow]Stopped[/yellow]")
    except ImportError:
        console.print("[red]PyAudio is required for microphone streaming.[/red]")
        console.print("Install with: pip install pyaudio")
        sys.exit(1)


@main.command()
def check():
    """Check which providers are configured."""
    console.print("[cyan]Checking provider configuration...[/cyan]\n")

    providers = get_providers()

    for provider in providers:
        status = "[green]✓ Configured[/green]" if provider.is_configured() else "[red]✗ Not configured[/red]"
        console.print(f"  {provider.name}: {status}")

    console.print("\n[dim]Set credentials in .env file or environment variables.[/dim]")


if __name__ == "__main__":
    main()
