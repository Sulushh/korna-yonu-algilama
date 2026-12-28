"""Demo dışı rastgele denemelerle karar kurallarının doğrulanması (araç üstü tavan modülü, 32 kHz simülasyon).

Her deneme: 1 sn trafik + 1,2 sn korna (ESC-50 5. kat) + 1 sn trafik; 0,25 sn adımlı canlı akış.
Yanlış alarm: yalnız trafik gürültüsü içeren uzun akışlarda dakika başına uyarı sayısı.
  python -m src.eval_live_v3 --n 150
"""
import argparse
import json

import numpy as np

from . import acoustics as A, audio, config as C, detectors, haptic
from .uctan_uca import horn_bank, make_noise
from .live import SR, circ_mean, hits, stream

CONDITIONS = {
    "gunluk": dict(ad="Günlük koşul: 5-10 m, korna gürültüden 10 dB güçlü, binalı sokak", dist=(5, 10), snr=10, scene="sokak"),
    "zor": dict(ad="Zor koşul: 10-25 m, korna gürültüden 0 dB (eşit güçte), binalı sokak", dist=(10, 25), snr=0, scene="sokak"),
}


def trial(det, mics, scene, horns, meta, rng, az, dist, snr):
    p, _ = A.source_position(scene, az, dist)
    true_az = float(np.degrees(np.arctan2(p[1] - scene.car_center[1], p[0] - scene.car_center[0])) % 360)
    h = horns[rng.integers(len(horns))]
    y = A.simulate(scene, mics, [(p, h)], fs=SR)
    n = int(3.2 * SR); sig = np.zeros((4, n)); m = min(n - SR, y.shape[1]); sig[:, SR:SR + m] = y[:, :m]
    noise = make_noise(scene, mics, rng, meta, n + SR)
    act = sig[:, SR:SR + len(h)]
    k = np.sqrt(np.mean(act ** 2) / 10 ** (snr / 10))
    x = sig + noise[:, SR:] * k
    fr = stream(det, mics, x, noise_ref=noise[:, :SR] * k)
    return fr, true_az


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=150); ap.add_argument("--noise_min", type=float, default=5)
    ap.add_argument("--seed", type=int, default=2024, help="2024 = eşik seçim seti, 2025 = ayrı doğrulama seti")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    meta = audio.load_meta(); horns = horn_bank(meta)
    det = detectors.load(next(m for m in detectors.available() if m["id"] == "v2"))
    mics = A.array_geometry("tavan")
    res, raw = {}, {}
    for cname, c in CONDITIONS.items():
        rng = np.random.default_rng(a.seed); scene = A.make_scene(c["scene"])
        cnt = {r: dict(tespit=0, dogru_bolge=0) for r in ["tek", "ardisik"]}
        raw[cname] = []
        for i in range(a.n):
            fr, true_az = trial(det, mics, scene, horns, meta, rng, rng.uniform(0, 360), rng.uniform(*c["dist"]), c["snr"])
            raw[cname].append(dict(true_az=true_az, frames=fr))
            for r in cnt:
                hh = hits(fr, det, r)
                # kornayı içeren pencereler: pencere [t-1, t] korna aralığı [1, 2.2] ile kesişiyor + 0,5 sn yankı
                sel = [f["est"] for f, ok in zip(fr, hh) if ok and f["t"] > 1.0 and f["t"] - 1 < 2.7]
                if sel:
                    cnt[r]["tespit"] += 1
                    cnt[r]["dogru_bolge"] += int(haptic.zone4(circ_mean(sel)) == haptic.zone4(true_az))
        res[cname] = dict(kosul=c["ad"], n=a.n, **{r: {k: f"{v}/{a.n}" for k, v in d.items()} for r, d in cnt.items()})
        print(res[cname], flush=True)
    # yanlış alarm: yalnız gürültü, uzun akış
    rng = np.random.default_rng(a.seed - 1925); scene = A.make_scene("sokak")
    seg, total, ev = 10.0, 0.0, {"tek": 0, "ardisik": 0}
    while total < a.noise_min * 60:
        n = int(seg * SR); noise = make_noise(scene, mics, rng, meta, n + SR)
        fr = stream(det, mics, noise[:, SR:], noise_ref=noise[:, :SR])
        raw.setdefault("gurultu", []).append(dict(frames=fr))
        for r in ev:
            hh = hits(fr, det, r)
            ev[r] += sum(1 for i, x in enumerate(hh) if x and (i == 0 or not hh[i - 1]))   # ardışık isabetler = 1 uyarı
        total += seg
    res["yanlis_alarm"] = dict(sure_dakika=round(total / 60, 1),
                               **{r: dict(uyari=v, dakika_basina=round(v / (total / 60), 2)) for r, v in ev.items()})
    print(res["yanlis_alarm"])
    (C.ROOT / "results_v3" / f"live_trials_raw{a.tag}.json").write_text(json.dumps(raw))
    (C.ROOT / "results_v3" / f"live_rule_validation{a.tag}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    import torch
    torch.set_num_threads(4)
    main()
