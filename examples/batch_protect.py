"""Batch protect multiple photos using the async client.

Usage:
    python examples/batch_protect.py input_dir/ output_dir/
    python examples/batch_protect.py input_dir/ output_dir/ --mode balanced
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from goop_face import AsyncGoopFaceClient


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


async def protect_one(
    client: AsyncGoopFaceClient,
    src: Path,
    dst: Path,
    mode: str,
) -> tuple[str, bool, str]:
    """Protect a single image. Returns (filename, success, message)."""
    try:
        result = await client.protect(src, mode=mode)
        dst.write_bytes(result.image_bytes)
        msg = (
            f"evasion={result.evasion_score:.1f}% "
            f"evaded={result.models_evaded}/{result.models_total} "
            f"ssim={result.ssim:.4f}"
        )
        return src.name, True, msg
    except Exception as exc:
        return src.name, False, str(exc)


async def main():
    parser = argparse.ArgumentParser(description="Batch protect photos")
    parser.add_argument("input_dir", type=Path, help="Directory of input images")
    parser.add_argument("output_dir", type=Path, help="Directory for protected images")
    parser.add_argument(
        "--mode",
        choices=["stealth", "balanced", "maximum"],
        default="balanced",
        help="Protection mode (default: balanced)",
    )
    parser.add_argument("--url", default="http://localhost:8900", help="Backend URL")
    parser.add_argument("--api-key", help="API key for authentication")
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        print(f"Error: {args.input_dir} is not a directory", file=sys.stderr)
        sys.exit(1)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(
        p for p in args.input_dir.iterdir()
        if p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not images:
        print(f"No images found in {args.input_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Processing {len(images)} images (mode={args.mode})...\n")

    async with AsyncGoopFaceClient(base_url=args.url, api_key=args.api_key) as client:
        tasks = [
            protect_one(client, img, args.output_dir / img.name, args.mode)
            for img in images
        ]
        results = await asyncio.gather(*tasks)

    succeeded = sum(1 for _, ok, _ in results if ok)
    failed = len(results) - succeeded

    for name, ok, msg in results:
        status = "OK" if ok else "FAIL"
        print(f"  [{status}] {name}: {msg}")

    print(f"\nDone: {succeeded} succeeded, {failed} failed out of {len(results)} images.")


if __name__ == "__main__":
    asyncio.run(main())
