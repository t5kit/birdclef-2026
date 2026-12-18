"""Log-mel front end and CNN (PyTorch). Everything exports to plain ONNX ops.

The STFT is a Conv1d with fixed DFT weights, so the ONNX model takes raw audio (batch, 160000)
and CPU inference needs nothing but ONNX Runtime.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from birdclef.features import mel_filterbank


class LogMel(nn.Module):
    def __init__(
        self,
        sample_rate: int = 32000,
        n_fft: int = 1024,
        hop_length: int = 320,
        n_mels: int = 128,
        fmin: float = 50.0,
        fmax: float = 14000.0,
    ) -> None:
        super().__init__()
        n_bins = n_fft // 2 + 1
        t = np.arange(n_fft)
        k = np.arange(n_bins)[:, None]
        window = np.hanning(n_fft)
        real = window * np.cos(2 * np.pi * k * t / n_fft)
        imag = -window * np.sin(2 * np.pi * k * t / n_fft)
        basis = np.concatenate([real, imag])[:, None, :].astype(np.float32)
        self.register_buffer("basis", torch.from_numpy(basis))
        fb = mel_filterbank(sample_rate, n_fft, n_mels, fmin, fmax)
        self.register_buffer("fb", torch.from_numpy(fb))
        self.hop, self.n_bins = hop_length, n_bins

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        """(batch, samples) -> (batch, 1, n_mels, frames)."""
        spec = nn.functional.conv1d(wave[:, None], self.basis, stride=self.hop)
        power = spec[:, : self.n_bins] ** 2 + spec[:, self.n_bins :] ** 2
        mel = torch.matmul(self.fb, power)
        return torch.log(mel + 1e-6)[:, None]


class DistilledCNN(nn.Module):
    """timm backbone on log-mel with three heads.

    - embed: predicts Perch's 1536-d embedding (distillation)
    - perch: predicts Perch's logits for the target species (distillation)
    - cls: species logits, trained on train_audio labels (and Perch's view of soundscapes)
    Exported outputs: `embedding` (the backbone's pooled features) and `logits` (cls).
    """

    def __init__(self, backbone: str, n_species: int, pretrained: bool = True) -> None:
        super().__init__()
        import timm

        self.frontend = LogMel()
        self.norm = nn.BatchNorm2d(1)
        self.backbone = timm.create_model(
            backbone, pretrained=pretrained, in_chans=1, num_classes=0, global_pool="avg"
        )
        dim = self.backbone.num_features
        self.embed = nn.Linear(dim, 1536)
        self.perch = nn.Linear(dim, n_species)
        self.cls = nn.Linear(dim, n_species)
        self.dropout = nn.Dropout(0.2)

    def features(self, wave: torch.Tensor) -> torch.Tensor:
        # The front end always runs in float32: under float16 autocast the STFT power of loud
        # audio exceeds 65504 (about 1 window in 15 of train_audio), and inf * 0 in the mel
        # matmul gives NaN, which BatchNorm spreads to the whole batch.
        with torch.autocast(wave.device.type, enabled=False):
            x = self.norm(self.frontend(wave.float()))
        return self.backbone(x)

    def forward(self, wave: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.dropout(self.features(wave))
        return {"embed": self.embed(h), "perch": self.perch(h), "cls": self.cls(h)}


class Exported(nn.Module):
    """What the ONNX file computes: (batch, 160000) -> pooled features, species logits."""

    def __init__(self, model: DistilledCNN) -> None:
        super().__init__()
        self.model = model

    def forward(self, wave: torch.Tensor):
        h = self.model.features(wave)
        return h, self.model.cls(h)
