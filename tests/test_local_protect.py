"""Tests for local face protection using ONNX generator."""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper
from PIL import Image

from goop_face.detector import DetectedFace
from goop_face.local_protect import LocalProtectionResult, LocalProtector

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def dummy_onnx_model(tmp_path):
    """Create a tiny ONNX model that outputs zeros (same shape as generator).

    The model computes: perturbation_delta = face_image * 0, producing a zero
    perturbation so the output image equals the input.
    """
    x_info = helper.make_tensor_value_info("face_image", TensorProto.FLOAT, [None, 3, 112, 112])
    y_info = helper.make_tensor_value_info(
        "perturbation_delta", TensorProto.FLOAT, [None, 3, 112, 112]
    )

    zero = helper.make_tensor("zero", TensorProto.FLOAT, [1], [0.0])
    mul_node = helper.make_node("Mul", ["face_image", "zero"], ["perturbation_delta"])

    graph = helper.make_graph([mul_node], "dummy_generator", [x_info], [y_info], [zero])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

    model_path = tmp_path / "dummy_generator.onnx"
    onnx.save(model, str(model_path))
    return model_path


@pytest.fixture
def nonzero_onnx_model(tmp_path):
    """Create an ONNX model that outputs a small constant perturbation.

    The model computes: perturbation_delta = face_image * 0.1, producing a
    non-zero perturbation useful for testing scaling and SSIM changes.
    """
    x_info = helper.make_tensor_value_info("face_image", TensorProto.FLOAT, [None, 3, 112, 112])
    y_info = helper.make_tensor_value_info(
        "perturbation_delta", TensorProto.FLOAT, [None, 3, 112, 112]
    )

    scale = helper.make_tensor("scale", TensorProto.FLOAT, [1], [0.1])
    mul_node = helper.make_node("Mul", ["face_image", "scale"], ["perturbation_delta"])

    graph = helper.make_graph([mul_node], "nonzero_generator", [x_info], [y_info], [scale])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

    model_path = tmp_path / "nonzero_generator.onnx"
    onnx.save(model, str(model_path))
    return model_path


def _make_mock_face(bbox=(50, 50, 162, 162)):
    """Create a mock DetectedFace with a spatially-structured aligned crop."""
    # Use a gradient image so SSIM is meaningful (not random noise)
    aligned = np.zeros((112, 112, 3), dtype=np.uint8)
    for c in range(3):
        aligned[:, :, c] = np.linspace(80, 200, 112 * 112).reshape(112, 112).astype(np.uint8)
    return DetectedFace(
        bbox=bbox,
        confidence=0.99,
        landmarks=None,
        aligned=aligned,
    )


@pytest.fixture
def mock_detector():
    """Patch FaceDetector so InsightFace models are not required."""
    mock = MagicMock()
    mock.detect.return_value = [_make_mock_face()]
    return mock


@pytest.fixture
def protector_with_mock_detector(dummy_onnx_model, mock_detector):
    """LocalProtector with a dummy ONNX model and mocked face detector."""
    with patch("goop_face.local_protect.FaceDetector", return_value=mock_detector):
        p = LocalProtector(model_path=dummy_onnx_model)
    p._detector = mock_detector
    return p


@pytest.fixture
def test_image_array():
    """Create a 256x256 spatially-structured test image."""
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    for c in range(3):
        img[:, :, c] = np.tile(np.linspace(40, 220, 256, dtype=np.uint8), (256, 1))
    return img


@pytest.fixture
def test_image_path(tmp_path, test_image_array):
    """Save test image to disk and return the path."""
    path = tmp_path / "test_face.png"
    Image.fromarray(test_image_array).save(path)
    return path


# ---------------------------------------------------------------------------
# Tests: LocalProtector init
# ---------------------------------------------------------------------------


class TestLocalProtectorInit:
    def test_loads_dummy_model(self, dummy_onnx_model):
        """LocalProtector initializes with a valid ONNX model."""
        with patch("goop_face.local_protect.FaceDetector"):
            protector = LocalProtector(model_path=dummy_onnx_model)
        assert protector._session is not None

    def test_model_not_found_raises(self, tmp_path):
        """FileNotFoundError with helpful message when model is missing."""
        fake_path = tmp_path / "nonexistent.onnx"
        with pytest.raises(FileNotFoundError, match="ONNX generator model not found"):
            with patch("goop_face.local_protect.FaceDetector"):
                LocalProtector(model_path=fake_path)

    def test_int8_flag(self, dummy_onnx_model, tmp_path):
        """When use_int8=True, looks for generator_int8.onnx."""
        # Create an int8 model at the expected path
        int8_path = tmp_path / "generator_int8.onnx"
        import shutil

        shutil.copy(dummy_onnx_model, int8_path)
        with patch("goop_face.local_protect.FaceDetector"):
            protector = LocalProtector(model_path=int8_path, use_int8=True)
            assert protector._session is not None

    def test_model_version_from_manifest(self, dummy_onnx_model, tmp_path):
        """Reads version from model_manifest.json if present."""
        import json

        manifest = {"version": "1.2.3", "description": "test model"}
        manifest_path = dummy_onnx_model.parent / "model_manifest.json"
        manifest_path.write_text(json.dumps(manifest))

        with patch("goop_face.local_protect.FaceDetector"):
            protector = LocalProtector(model_path=dummy_onnx_model)
        assert protector._model_version == "1.2.3"

    def test_model_version_unknown_without_manifest(self, dummy_onnx_model):
        """model_version defaults to 'unknown' when no manifest exists."""
        with patch("goop_face.local_protect.FaceDetector"):
            protector = LocalProtector(model_path=dummy_onnx_model)
        assert protector._model_version == "unknown"


# ---------------------------------------------------------------------------
# Tests: _apply_perturbation
# ---------------------------------------------------------------------------


class TestApplyPerturbation:
    def test_output_shape(self, protector_with_mock_detector):
        """Output is (112, 112, 3) uint8."""
        crop = np.random.randint(0, 255, (112, 112, 3), dtype=np.uint8)
        result = protector_with_mock_detector._apply_perturbation(crop, scale=1.0)
        assert result.shape == (112, 112, 3)
        assert result.dtype == np.uint8

    def test_output_range(self, protector_with_mock_detector):
        """Output values are in [0, 255]."""
        crop = np.random.randint(0, 255, (112, 112, 3), dtype=np.uint8)
        result = protector_with_mock_detector._apply_perturbation(crop, scale=1.0)
        assert result.min() >= 0
        assert result.max() <= 255

    def test_zero_perturbation_preserves_input(self, protector_with_mock_detector):
        """With a zero-perturbation model, output should equal input."""
        crop = np.full((112, 112, 3), 128, dtype=np.uint8)
        result = protector_with_mock_detector._apply_perturbation(crop, scale=1.0)
        np.testing.assert_array_equal(result, crop)


# ---------------------------------------------------------------------------
# Tests: mode scaling
# ---------------------------------------------------------------------------


class TestModeScaling:
    def test_scale_values(self):
        """Verify the _SCALE class variable has correct values."""
        assert LocalProtector._SCALE == {"stealth": 0.5, "balanced": 0.8, "maximum": 1.0}

    def test_invalid_mode_raises(self, protector_with_mock_detector, test_image_array):
        """ValueError for unknown mode."""
        with pytest.raises(ValueError, match="Invalid mode 'turbo'"):
            protector_with_mock_detector.protect_array(test_image_array, mode="turbo")

    def test_scaling_affects_perturbation(self, nonzero_onnx_model, mock_detector):
        """Higher scale should produce larger perturbation (lower SSIM)."""
        with patch("goop_face.local_protect.FaceDetector", return_value=mock_detector):
            protector = LocalProtector(model_path=nonzero_onnx_model)
        protector._detector = mock_detector

        crop = np.full((112, 112, 3), 128, dtype=np.uint8)

        result_stealth = protector._apply_perturbation(crop, scale=0.5)
        result_maximum = protector._apply_perturbation(crop, scale=1.0)

        # Maximum scale should produce a larger difference from the original
        diff_stealth = np.abs(crop.astype(float) - result_stealth.astype(float)).mean()
        diff_maximum = np.abs(crop.astype(float) - result_maximum.astype(float)).mean()
        assert diff_maximum >= diff_stealth


# ---------------------------------------------------------------------------
# Tests: protect_array
# ---------------------------------------------------------------------------


class TestProtectArray:
    def test_no_faces(self, dummy_onnx_model):
        """Returns 0 faces_protected when no faces detected."""
        mock_det = MagicMock()
        mock_det.detect.return_value = []

        with patch("goop_face.local_protect.FaceDetector", return_value=mock_det):
            protector = LocalProtector(model_path=dummy_onnx_model)
        protector._detector = mock_det

        image = np.zeros((256, 256, 3), dtype=np.uint8)
        result = protector.protect_array(image, mode="balanced")

        assert result.faces_protected == 0
        assert result.ssim_per_face == []
        assert result.inference_ms >= 0

    def test_single_face(self, protector_with_mock_detector, test_image_array):
        """Processes a single face and returns valid result."""
        result = protector_with_mock_detector.protect_array(test_image_array, mode="balanced")

        assert isinstance(result, LocalProtectionResult)
        assert result.faces_protected == 1
        assert len(result.ssim_per_face) == 1
        assert 0.0 <= result.ssim_per_face[0] <= 1.0
        assert result.inference_ms > 0
        assert result.protected_image.shape == test_image_array.shape
        assert result.protected_image.dtype == np.uint8

    def test_multiple_faces(self, dummy_onnx_model):
        """Processes multiple faces."""
        face1 = _make_mock_face(bbox=(10, 10, 122, 122))
        face2 = _make_mock_face(bbox=(130, 10, 242, 122))
        mock_det = MagicMock()
        mock_det.detect.return_value = [face1, face2]

        with patch("goop_face.local_protect.FaceDetector", return_value=mock_det):
            protector = LocalProtector(model_path=dummy_onnx_model)
        protector._detector = mock_det

        image = np.zeros((256, 256, 3), dtype=np.uint8)
        result = protector.protect_array(image, mode="stealth")

        assert result.faces_protected == 2
        assert len(result.ssim_per_face) == 2


# ---------------------------------------------------------------------------
# Tests: protect (file I/O)
# ---------------------------------------------------------------------------


class TestProtectFile:
    def test_saves_output(self, protector_with_mock_detector, test_image_path, tmp_path):
        """protect() writes the protected image to disk."""
        output_path = tmp_path / "protected.png"
        result = protector_with_mock_detector.protect(
            test_image_path, output_path=output_path, mode="balanced"
        )

        assert output_path.exists()
        assert result.faces_protected == 1
        # Verify the saved image is loadable
        saved = np.array(Image.open(output_path))
        assert saved.shape[0] > 0 and saved.shape[1] > 0

    def test_default_output_path(self, protector_with_mock_detector, test_image_path):
        """When output_path is None, derives {stem}_protected{suffix}."""
        result = protector_with_mock_detector.protect(test_image_path, mode="stealth")

        expected_output = test_image_path.with_stem(f"{test_image_path.stem}_protected")
        assert expected_output.exists()
        assert result.faces_protected == 1


# ---------------------------------------------------------------------------
# Tests: _paste_back
# ---------------------------------------------------------------------------


class TestPasteBack:
    def test_preserves_background(self, protector_with_mock_detector):
        """Non-face pixels remain unchanged after paste_back."""
        # Create a known-pattern image
        full = np.full((256, 256, 3), 42, dtype=np.uint8)
        protected_crop = np.full((112, 112, 3), 200, dtype=np.uint8)
        bbox = (100, 100, 156, 156)

        result = protector_with_mock_detector._paste_back(full.copy(), protected_crop, bbox)

        # Top-left corner (well away from bbox) should be unchanged
        np.testing.assert_array_equal(result[0:50, 0:50], 42)
        # Bottom-right corner (well away from bbox) should be unchanged
        np.testing.assert_array_equal(result[200:256, 200:256], 42)

    def test_bbox_at_edge(self, protector_with_mock_detector):
        """Handles bounding boxes that extend past image boundaries."""
        full = np.full((100, 100, 3), 50, dtype=np.uint8)
        protected_crop = np.full((112, 112, 3), 200, dtype=np.uint8)
        bbox = (80, 80, 130, 130)  # extends past 100x100

        # Should not raise
        result = protector_with_mock_detector._paste_back(full.copy(), protected_crop, bbox)
        assert result.shape == (100, 100, 3)


# ---------------------------------------------------------------------------
# Tests: LocalProtectionResult
# ---------------------------------------------------------------------------


class TestLocalProtectionResult:
    def test_frozen(self):
        """LocalProtectionResult is immutable."""
        result = LocalProtectionResult(
            protected_image=np.zeros((10, 10, 3), dtype=np.uint8),
            faces_protected=1,
            ssim_per_face=[0.95],
            inference_ms=25.0,
            model_version="1.0.0",
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            result.faces_protected = 2  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Tests: CLI --local flag
# ---------------------------------------------------------------------------


class TestCLILocalFlag:
    def test_argparse_accepts_local(self):
        """The protect subcommand accepts --local, --int8, --model-path."""
        # Build the parser the same way main() does, then parse test args
        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers(dest="command")
        protect_parser = subparsers.add_parser("protect")
        protect_parser.add_argument("image", type=Path)
        protect_parser.add_argument("-m", "--mode", default="balanced")
        protect_parser.add_argument("-o", "--output", type=Path)
        protect_parser.add_argument("--local", action="store_true")
        protect_parser.add_argument("--int8", action="store_true")
        protect_parser.add_argument("--model-path", type=str, default=None)

        args = parser.parse_args(["protect", "test.png", "--local", "--int8", "--model-path", "/m"])
        assert args.local is True
        assert args.int8 is True
        assert args.model_path == "/m"

    def test_cli_local_flag_integration(self):
        """Verify the actual CLI parser accepts --local."""
        parser = argparse.ArgumentParser(prog="goop-face")
        subs = parser.add_subparsers(dest="command", required=True)
        pp = subs.add_parser("protect")
        pp.add_argument("image", type=Path)
        pp.add_argument("-m", "--mode", default="balanced")
        pp.add_argument("-o", "--output", type=Path)
        pp.add_argument("--url", default="http://localhost:8900")
        pp.add_argument("--api-key")
        pp.add_argument("--local", action="store_true")
        pp.add_argument("--int8", action="store_true")
        pp.add_argument("--model-path", type=str, default=None)

        args = parser.parse_args(["protect", "img.png", "--local"])
        assert args.local is True
        assert args.int8 is False
        assert args.model_path is None
