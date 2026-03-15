"""CLI entry point for goop-face."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        prog="goop-face",
        description="Protect facial images from recognition systems",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # protect
    protect_parser = subparsers.add_parser("protect", help="Protect a facial image")
    protect_parser.add_argument("image", type=Path, help="Input image path")
    protect_parser.add_argument(
        "-m",
        "--mode",
        choices=["stealth", "balanced", "maximum"],
        default="balanced",
        help="Protection mode (default: balanced)",
    )
    protect_parser.add_argument("-o", "--output", type=Path, help="Output path")
    protect_parser.add_argument("--url", default="http://localhost:8900", help="Backend URL")
    protect_parser.add_argument("--api-key", help="API key for authentication")
    protect_parser.add_argument(
        "--local",
        action="store_true",
        help="Use local ONNX generator instead of backend (no GPU required)",
    )
    protect_parser.add_argument(
        "--int8",
        action="store_true",
        help="Use INT8 quantized model (faster, slightly lower quality)",
    )
    protect_parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Custom ONNX model path for local protection",
    )

    # analyze
    analyze_parser = subparsers.add_parser("analyze", help="Analyze FR vulnerability")
    analyze_parser.add_argument("image", type=Path, help="Input image path")
    analyze_parser.add_argument("--url", default="http://localhost:8900", help="Backend URL")
    analyze_parser.add_argument("--api-key", help="API key for authentication")

    # detect
    detect_parser = subparsers.add_parser("detect", help="Detect faces in an image")
    detect_parser.add_argument("image", type=Path, help="Input image path")

    args = parser.parse_args()

    if args.command == "detect":
        _cmd_detect(args)
    elif args.command == "protect":
        _cmd_protect(args)
    elif args.command == "analyze":
        _cmd_analyze(args)


def _cmd_detect(args):
    from goop_face.detector import FaceDetector

    detector = FaceDetector()
    faces = detector.detect(args.image)
    print(f"Detected {len(faces)} face(s) in {args.image}")
    for i, face in enumerate(faces):
        x1, y1, x2, y2 = face.bbox
        w, h = x2 - x1, y2 - y1
        print(f"  [{i}] {w}x{h} at ({x1},{y1}) confidence={face.confidence:.3f}")


def _cmd_protect(args):
    if args.local:
        from goop_face.local_protect import LocalProtector

        try:
            protector = LocalProtector(
                model_path=Path(args.model_path) if args.model_path else None,
                use_int8=args.int8,
            )
        except FileNotFoundError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)

        output = args.output or args.image.with_stem(f"{args.image.stem}_protected")
        try:
            result = protector.protect(args.image, output_path=output, mode=args.mode)
        except Exception as e:
            print(f"Local protection failed: {e}", file=sys.stderr)
            sys.exit(1)

        print(f"Protected {result.faces_protected} face(s)")
        print(f"Saved to: {output}")
        print(f"SSIM: {[f'{s:.4f}' for s in result.ssim_per_face]}")
        print(f"Inference: {result.inference_ms:.1f}ms")
        return

    from goop_face.client import GoopFaceClient
    from goop_face.detector import FaceDetector

    detector = FaceDetector()
    if not detector.has_face(args.image):
        print(f"No face detected in {args.image}", file=sys.stderr)
        sys.exit(1)

    output = args.output or args.image.with_stem(f"{args.image.stem}_protected")

    with GoopFaceClient(base_url=args.url, api_key=args.api_key) as client:
        result = client.protect(args.image, mode=args.mode)

    output.write_bytes(result.image_bytes)
    print(f"Protected: {output}")
    print(f"  Evasion score: {result.evasion_score:.1f}%")
    print(f"  Models evaded: {result.models_evaded}/{result.models_total}")
    print(f"  Visual similarity (SSIM): {result.ssim:.4f}")


def _cmd_analyze(args):
    import json

    from goop_face.client import GoopFaceClient

    with GoopFaceClient(base_url=args.url, api_key=args.api_key) as client:
        report = client.analyze(args.image)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
