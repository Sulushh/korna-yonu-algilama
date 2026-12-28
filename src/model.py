"""Küçük CNN korna dedektörü (~25 bin parametre; Raspberry Pi / ESP32-S3 sınıfı cihazlara sığar)."""
import torch
import torch.nn as nn


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class HornCNN(nn.Module):
    def __init__(self, n_mels=64):
        super().__init__()
        self.features = nn.Sequential(_block(1, 16), _block(16, 32), _block(32, 48), _block(48, 64))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, x):          # x: (B, 1, n_mels, frames)
        h = self.features(x)
        h = h.mean(dim=(2, 3))     # global ortalama havuzlama
        return self.head(h).squeeze(-1)   # logit


def n_params(m):
    return sum(p.numel() for p in m.parameters())
