"""Protect a photo from facial recognition.

Usage:
    python examples/protect_photo.py input.jpg output.jpg
    python examples/protect_photo.py input.jpg output.jpg --mode maximum
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from goop_face import GoopFaceClient


def main():
    parser = argparse.ArgumentParser(description="Protect a photo from facial recognition")
    parser.add_argument("input", type=Path, help="Input image path")
    parser.add_argument("output", type=Path, help="Output image path")
    parser.add_argument(
        "--mode",
        choices=["stealth", "balanced", "maximum"],
        default="balanced",
        help="Protection mode (default: balanced)",
    )
    parser.add_argument("--url", default="http://localhost:8900", help="Backend URL")
    parser.add_argument("--api-key", help="API key for authentication")
    args = parser.parse_args()

    if not args.input.exists():
        print(f"Error: {args.input} not found", file=sys.stderr)
        sys.exit(1)

    def on_progress(status: str) -> None:
        print(f"  [{status}]")

    with GoopFaceClient(base_url=args.url, api_key=args.api_key) as client:
        print(f"Protecting {args.input} (mode={args.mode})...")
        result = client.protect(args.input, mode=args.mode, progress=on_progress)

    args.output.write_bytes(result.image_bytes)

    print(f"\nSaved to {args.output}")
    print(f"  Evasion score:  {result.evasion_score:.1f}%")
    print(f"  Models evaded:  {result.models_evaded}/{result.models_total}")
    print(f"  SSIM:           {result.ssim:.4f}")
    print(f"  LPIPS:          {result.lpips:.4f}")


if __name__ == "__main__":
    main()
