"""Tests for quality validator."""

import numpy as np
import pytest
from PIL import Image

from goop_face.validator import QualityValidator


@pytest.fixture
def tmp_images(tmp_path):
    """Create a pair of test images."""
    orig = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    orig_path = tmp_path / "original.png"
    Image.fromarray(orig).save(orig_path)

    # Near-identical image (small perturbation)
    similar = np.clip(orig.astype(np.int16) + np.random.randint(-5, 5, orig.shape), 0, 255)
    similar_path = tmp_path / "similar.png"
    Image.fromarray(similar.astype(np.uint8)).save(similar_path)

    # Very different image
    different = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    different_path = tmp_path / "different.png"
    Image.fromarray(different).save(different_path)

    return orig_path, similar_path, different_path


def test_identical_images_pass(tmp_images):
    orig_path, _, _ = tmp_images
    validator = QualityValidator()
    result = validator.validate(orig_path, orig_path)
    assert result.passed
    assert result.ssim > 0.99


def test_similar_images_pass(tmp_images):
    orig_path, similar_path, _ = tmp_images
    validator = QualityValidator(min_ssim=0.8)
    result = validator.validate(orig_path, similar_path)
    assert result.ssim > 0.8


def test_different_images_low_ssim(tmp_images):
    orig_path, _, different_path = tmp_images
    validator = QualityValidator(min_ssim=0.9)
    result = validator.validate(orig_path, different_path)
    assert result.ssim < 0.9


def test_shape_mismatch_fails(tmp_path):
    img1 = tmp_path / "a.png"
    img2 = tmp_path / "b.png"
    Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).save(img1)
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(img2)

    validator = QualityValidator()
    result = validator.validate(img1, img2)
    assert not result.passed
    assert "Shape mismatch" in result.issues[0]
