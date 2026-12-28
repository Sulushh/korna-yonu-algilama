"""Tahmin edilen korna yönünü 4 motorlu titreşimli oturma pedine eşleme.

Motor yerleşimi (sürücü koltuğu, üstten bakış):
    ÖN   (0°)   : oturma minderinin ön kenarı (dizlerin altı)
    SOL  (90°)  : minderin sol kenarı
    ARKA (180°) : minderin arka kenarı / sırt dayanağının altı
    SAĞ  (270°) : minderin sağ kenarı
"""
from collections import deque
from dataclasses import dataclass, field

import numpy as np

MOTORS = ["ÖN", "SOL", "ARKA", "SAĞ"]
MOTOR_AZ = np.array([0.0, 90.0, 180.0, 270.0])


def zone4(az_deg):
    """Azimutu 4 bölgeye ayırır (±45° sektörler). 0=ÖN 1=SOL 2=ARKA 3=SAĞ."""
    return (np.round(np.asarray(az_deg) / 90.0).astype(int)) % 4


def zone8(az_deg):
    return (np.round(np.asarray(az_deg) / 45.0).astype(int)) % 8


def motor_intensities(az_deg: float, mode: str = "ara", level: float = 1.0) -> np.ndarray:
    """Her motor için 0-1 arası titreşim şiddeti.
    mode="bolge": yalnızca en yakın motor çalışır (4 yön).
    mode="ara"   : komşu iki motor güç-korumalı (cos/sin) oranla çalışır; deride iki motor arasında
                   "hayalet" (phantom) titreşim algısı oluşur ve 8+ yön ayırt edilebilir.
    """
    out = np.zeros(4)
    if mode == "bolge":
        out[zone4(az_deg)] = level
        return out
    a = az_deg % 360
    k = int(a // 90) % 4
    frac = (a - 90 * k) / 90.0
    out[k] = np.cos(frac * np.pi / 2) * level
    out[(k + 1) % 4] = np.sin(frac * np.pi / 2) * level
    return out


def level_from_spl(rms_dbfs: float, lo=-50.0, hi=-15.0) -> float:
    """Kornanın mikrofondaki seviyesini (yakınlık göstergesi) 0.4-1.0 titreşim şiddetine çevirir."""
    return float(np.clip(0.4 + 0.6 * (rms_dbfs - lo) / (hi - lo), 0.4, 1.0))


@dataclass
class HapticController:
    """Zaman içinde kararlı çıktı: kısa yanlış alarmları bastırır, titreşimi bir süre tutar."""
    threshold: float = 0.5        # CNN korna olasılığı eşiği
    min_hits: int = 1             # son N pencerede kaç tespit gerekli
    window: int = 2
    hold_s: float = 1.5           # son tespitten sonra titreşimin süreceği zaman
    mode: str = "ara"
    _hist: deque = field(default_factory=lambda: deque(maxlen=8))
    _az: deque = field(default_factory=lambda: deque(maxlen=3))
    _last_t: float = -1e9
    _last_out: np.ndarray = field(default_factory=lambda: np.zeros(4))

    def update(self, t: float, p_horn: float, az_deg: float, level: float = 1.0) -> np.ndarray:
        hit = p_horn >= self.threshold
        self._hist.append(hit)
        if hit:
            if t - self._last_t > self.hold_s:   # yeni korna olayı: eski açıları unut
                self._az.clear()
            self._az.append(np.radians(az_deg))
        recent = list(self._hist)[-self.window:]
        if hit and sum(recent) >= self.min_hits:
            # açıların dairesel ortalaması (0°/360° geçişinde doğru çalışır)
            a = np.degrees(np.arctan2(np.mean(np.sin(self._az)), np.mean(np.cos(self._az)))) % 360
            self._last_out = motor_intensities(a, self.mode, level)
            self._last_t = t
        if t - self._last_t > self.hold_s:
            self._last_out = np.zeros(4)
        return self._last_out
