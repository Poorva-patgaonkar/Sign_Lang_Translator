"""
Unit tests for neural network architectures, baselines, and ONNX export.
"""
import os
import tempfile
import torch
import pytest
from src.models.cnn_lstm import SignLanguageCNNLSTM
from src.models.baselines import SingleFrameMLP, PureCNN, PureLSTM
from src.models.export import export_to_onnx, verify_onnx_parity


def test_cnn_lstm_forward():
    model = SignLanguageCNNLSTM(in_features=126, num_classes=51)
    x = torch.randn(4, 30, 126)  # Batch of 4 sequences
    logits = model(x)
    assert logits.shape == (4, 51)

    preds, conf = model.predict_with_confidence(x)
    assert preds.shape == (4,)
    assert conf.shape == (4,)
    assert (conf >= 0.0).all() and (conf <= 1.0).all()


def test_baselines_forward():
    x = torch.randn(4, 30, 126)

    mlp = SingleFrameMLP(in_features=126, num_classes=51)
    assert mlp(x).shape == (4, 51)

    cnn = PureCNN(in_features=126, num_classes=51)
    assert cnn(x).shape == (4, 51)

    lstm = PureLSTM(in_features=126, num_classes=51)
    assert lstm(x).shape == (4, 51)


def test_onnx_export_and_parity():
    model = SignLanguageCNNLSTM(in_features=126, num_classes=10)
    with tempfile.TemporaryDirectory() as tmpdir:
        onnx_path = os.path.join(tmpdir, "test_model.onnx")
        export_to_onnx(model, onnx_path, sequence_length=30, feature_dim=126)
        assert os.path.exists(onnx_path)

        max_diff = verify_onnx_parity(model, onnx_path, sequence_length=30, feature_dim=126)
        # Parity check: difference between PyTorch and ONNX Runtime must be minimal (< 1e-3)
        assert max_diff < 1e-3
