"""Araç etrafındaki akustik ortamın pyroomacoustics ile simülasyonu.

Koordinatlar (araç merkezli, üstten bakış):
  +x = aracın önü, +y = aracın solu, azimut 0° = ön, 90° = sol, 180° = arka, 270° = sağ
  (saat yönünün tersine, matematik konvansiyonu).
"""
from dataclasses import dataclass

import numpy as np
import pyroomacoustics as pra

from . import config as C

CAR_LEN, CAR_WID = 4.5, 1.8


def array_geometry(name: str) -> np.ndarray:
    """(3, 4) mikrofon konumları, araç merkezine göre (metre)."""
    if name == "tavan":       # tek parça tavan modülü: 15 cm kenarlı kare, 1.5 m yükseklik
        d = 0.075
        xy = np.array([[d, d], [d, -d], [-d, -d], [-d, d]]).T
        z = np.full(4, 1.5)
    elif name == "kose":      # 4 köşe (tampon) mikrofonu, 0.6 m yükseklik
        a, b = CAR_LEN / 2 - 0.1, CAR_WID / 2 - 0.05
        xy = np.array([[a, b], [a, -b], [-a, -b], [-a, b]]).T
        z = np.full(4, 0.6)
    else:
        raise ValueError(name)
    return np.vstack([xy, z])


ARRAYS = {"tavan": "Tavan modülü (15 cm kare)", "kose": "Köşe mikrofonları (4.3 × 1.7 m)"}
SCENES = {"acik_yol": "Açık yol (yalnız zemin yansıması)", "sokak": "Binalı sokak (yankılı kanyon)"}


@dataclass
class Scene:
    room_dim: np.ndarray
    car_center: np.ndarray
    materials: dict
    max_order: int

    def inside(self, p, margin=0.5):
        return np.all(p > margin) and np.all(p < self.room_dim - margin)


def make_scene(name: str) -> Scene:
    absorb = lambda e: pra.Material(energy_absorption=e)
    if name == "acik_yol":
        dim = np.array([120.0, 120.0, 40.0])
        mats = dict(east=absorb(0.99), west=absorb(0.99), north=absorb(0.99), south=absorb(0.99),
                    floor=absorb(0.10), ceiling=absorb(0.99))   # asfalt yansıtıcı, gerisi açık hava
        return Scene(dim, np.array([60.0, 60.0, 0.0]), mats, 1)
    if name == "sokak":
        dim = np.array([120.0, 24.0, 40.0])
        mats = dict(east=absorb(0.99), west=absorb(0.99),        # sokağın iki ucu açık
                    north=absorb(0.15), south=absorb(0.15),      # bina cepheleri
                    floor=absorb(0.10), ceiling=absorb(0.99))
        return Scene(dim, np.array([60.0, 10.0, 0.0]), mats, 6)  # araç sağ şeritte
    raise ValueError(name)


def source_position(scene: Scene, az_deg: float, dist: float, height=0.8):
    """Azimut/mesafeden kaynak konumu. Oda dışında kalırsa mesafe kısaltılır; gerçek mesafeyi döndürür."""
    u = np.array([np.cos(np.radians(az_deg)), np.sin(np.radians(az_deg))])
    d = dist
    while d > 1.0:
        p = np.r_[scene.car_center[:2] + d * u, height]
        if scene.inside(p):
            return p, d
        d *= 0.9
    raise RuntimeError("kaynak yerleştirilemedi")


def simulate(scene: Scene, mics_rel: np.ndarray, sources, fs=C.FS) -> np.ndarray:
    """sources: [(konum(3,), sinyal)] -> (4, T) mikrofon sinyalleri."""
    room = pra.ShoeBox(scene.room_dim, fs=fs, materials=scene.materials, max_order=scene.max_order,
                       air_absorption=True)
    for p, s in sources:
        room.add_source(p, signal=s)
    mics = mics_rel + scene.car_center[:, None]
    room.add_microphone_array(pra.MicrophoneArray(mics, fs))
    room.simulate()
    return room.mic_array.signals
