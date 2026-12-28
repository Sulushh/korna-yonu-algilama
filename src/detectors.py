"""Korna dedektörleri için tak-çıkar kayıt sistemi.

Arayüz ve demolar modelleri yalnızca bu arayüz üzerinden kullanır:
    det.name        : ekranda görünen ad
    det.threshold   : karar eşiği (manifestte "threshold" verilirse o, yoksa modelin kendi değeri)
    det.rule        : karar kuralı, "tek" ya da "ardisik" (manifestte "rule")
    det.sample_rate : beklediği örnekleme hızı (Hz)
    det.prob(W)     : (B, T) 1 sn pencereler -> (B,) korna olasılığı

YENİ MODEL EKLEMEK: models/ klasörüne bir manifest (*.json) koyun, ör.
    {"id": "v4", "type": "efficientat_lr", "name": "Model v4", "file": "horn_v4.npz", "order": 0}
Bir manifesti gizlemek için "enabled": false yazın.
Yeni bir model türü gerekiyorsa aşağıya @register("tur_adi") ile bir sınıf ekleyin. Başka hiçbir dosya değişmez.
"""
import json
from pathlib import Path

import numpy as np

from . import config as C

_TYPES = {}


def register(type_name):
    def deco(cls):
        _TYPES[type_name] = cls
        return cls
    return deco


@register("efficientat_lr")
class EfficientATLR:
    """EfficientAT (AudioSet) gömmesi + lojistik regresyon; ağırlıklar düz numpy (.npz) olarak."""
    sample_rate = 32_000

    def __init__(self, file, threshold=None, threshold2=None, **_):
        from .pretrained_embed import Embedder
        d = np.load(C.MODEL_DIR / file)
        self.mean, self.scale, self.coef, self.b = d["mean"], d["scale"], d["coef"], float(d["intercept"])
        self.threshold, self.features = float(d["threshold"]), str(d["features"])
        # ardışık 2 pencere kuralının eşiği (iç içe ÇD'de aynı katın iç doğrulamasında seçildi)
        self.threshold2 = float(d["threshold2"]) if "threshold2" in d else None
        self.threshold_model, self.threshold2_model = self.threshold, self.threshold2   # modelin kendi (ESC-50) eşikleri
        if threshold is not None:       # manifestte verilen çalışma eşiği (bkz. results_v3/esik_secimi.json)
            self.threshold = float(threshold)
        if threshold2 is not None:
            self.threshold2 = float(threshold2)
        self.emb = Embedder("mn10_as")

    def prob(self, W):
        W = np.atleast_2d(W).astype(np.float32)
        if self.features == "tile":
            z = self.emb(W, tile=5)[0]
        elif self.features == "notile":
            z = self.emb(W, tile=1)[0]
        else:   # concat
            z = np.hstack([self.emb(W, tile=5)[0], self.emb(W, tile=1)[0]])
        z = (z - self.mean) / self.scale
        return 1 / (1 + np.exp(-(z @ self.coef + self.b)))


def available():
    """models/*.json manifestlerini sırayla döndürür."""
    out = []
    for p in sorted(Path(C.MODEL_DIR).glob("*.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        if m.get("enabled", True) and m.get("type") in _TYPES and (C.MODEL_DIR / m["file"]).exists():
            out.append(m)
    return sorted(out, key=lambda m: m.get("order", 99))


def load(manifest):
    det = _TYPES[manifest["type"]](**manifest)
    det.name, det.id = manifest["name"], manifest["id"]
    det.description = manifest.get("description", "")
    det.rule = manifest.get("rule", "tek")        # "tek" veya "ardisik" (bkz. src/live.py)
    return det
