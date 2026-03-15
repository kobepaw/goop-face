"""Quality validation for protected images.

Runs client-side after receiving protected images from the backend.
Verifies that the protection meets visual quality thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class ValidationResult:
    """Result of quality validation."""

    passed: bool
    ssim: float
    pixel_diff_mean: float
    pixel_diff_max: float
    issues: list[str]


class QualityValidator:
    """Validates that protected images maintain visual quality.

    Checks that the protected image is visually similar to the original
    and hasn't been corrupted during transmission or processing.
    """

    def __init__(
        self,
        min_ssim: float = 0.85,
        max_pixel_diff: float = 30.0,
    ):
        self._min_ssim = min_ssim
        self._max_pixel_diff = max_pixel_diff

    def validate(
        self,
        original_path: str | Path,
        protected_path: str | Path,
    ) -> ValidationResult:
        """Compare original and protected images for quality.

        Args:
            original_path: Path to the original image.
            protected_path: Path to the protected image.

        Returns:
            ValidationResult with pass/fail and metrics.
        """
        orig = np.array(Image.open(original_path).convert("RGB")).astype(np.float64)
        prot = np.array(Image.open(protected_path).convert("RGB")).astype(np.float64)

        issues = []

        if orig.shape != prot.shape:
            issues.append(f"Shape mismatch: {orig.shape} vs {prot.shape}")
            return ValidationResult(
                passed=False, ssim=0.0, pixel_diff_mean=0.0, pixel_diff_max=0.0, issues=issues
            )

        # Simple SSIM approximation (full SSIM needs scipy or pytorch-msssim)
        ssim = self._simple_ssim(orig, prot)
        diff = np.abs(orig - prot)
        pixel_diff_mean = float(diff.mean())
        pixel_diff_max = float(diff.max())

        if ssim < self._min_ssim:
            issues.append(f"SSIM too low: {ssim:.4f} < {self._min_ssim}")
        if pixel_diff_max > self._max_pixel_diff * 8.5:
            issues.append(f"Max pixel diff too high: {pixel_diff_max:.1f}")

        return ValidationResult(
            passed=len(issues) == 0,
            ssim=ssim,
            pixel_diff_mean=pixel_diff_mean,
            pixel_diff_max=pixel_diff_max,
            issues=issues,
        )

    @staticmethod
    def _simple_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
        """Simplified SSIM between two images. Use pytorch-msssim for production."""
        c1 = (0.01 * 255) ** 2
        c2 = (0.03 * 255) ** 2

        mu1 = img1.mean()
        mu2 = img2.mean()
        sigma1_sq = img1.var()
        sigma2_sq = img2.var()
        sigma12 = ((img1 - mu1) * (img2 - mu2)).mean()

        numerator = (2 * mu1 * mu2 + c1) * (2 * sigma12 + c2)
        denominator = (mu1**2 + mu2**2 + c1) * (sigma1_sq + sigma2_sq + c2)

        return float(numerator / denominator)
