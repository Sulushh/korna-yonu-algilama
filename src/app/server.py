"""Korna Yönü Asistanı — tarayıcıda açılan demo uygulaması.

    python -m src.app            (Mac'te: "Korna Asistanı.command" dosyasına çift tıklayın)

Ekrandaki her sonuç gerçek model çıktısıdır ve her basışta canlı hesaplanır (önbellek yok): pyroomacoustics ile
4 mikrofonlu tavan modülüne gelen ses simüle edilir, 0,25 sn adımlı 1 sn pencerelerde yön tahmini + hüzme +
korna tanıma çalışır, karar kuralı uygulanır. Kaçan kornalar olasılık ve eşikle birlikte olduğu gibi gösterilir.
Tüm kornalar ve arka plan sesleri ESC-50'nin 5. katından gelir; model 1-4. katlarla eğitildiği için bunları hiç duymadı.
"""
import base64
import io
import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from .. import acoustics as A, audio, config as C, detectors, doa, haptic
from ..live import SR, circ_mean, hits, stream
from ..uctan_uca import DUR, EVENTS, horn_bank, make_noise

STATIC = Path(__file__).parent / "static"
ZONES = ["ÖN", "SOL", "ARKA", "SAĞ"]
ZONES8 = ["ön", "sol-ön", "sol", "sol-arka", "arka", "sağ-arka", "sağ", "sağ-ön"]


# 15 sn senaryolar: korna zamanları ve yönleri src/uctan_uca.py EVENTS listesinden
SCENARIOS = {
    "gunluk": dict(ad="Günlük koşul", aciklama="Kornalar 5-10 m uzakta, her korna trafik gürültüsünden 10 dB güçlü (normal şehir içi trafik).",
                   dist=(5, 10), snr=10),
    "zor": dict(ad="Zor koşul", aciklama="Kornalar 8-20 m uzakta, gürültü yalnızca ilk kornaya göre ayarlı, "
                                         "bu yüzden uzaktaki kornalar gürültüye çok daha yakın.", dist=None, snr=10),
}


class Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self.meta = audio.load_meta()
        self.horns = horn_bank(self.meta)
        self.horn_names = list(self.meta[(self.meta.fold == 5) & (self.meta.category == "car_horn")].filename)
        self.manifests = {m["id"]: m for m in detectors.available()}
        self.dets = {}
        self.mics = A.array_geometry("tavan")

    def det(self, mid, mode=None):
        if mid not in self.dets:
            self.dets[mid] = detectors.load(self.manifests[mid])
        det, m = self.dets[mid], self.manifests[mid]
        modes = m.get("modes") or {}
        mode = mode if mode in modes else m.get("default_mode")
        if mode in modes:      # çalışma modu: eşik ve karar kuralı (manifestte)
            md = modes[mode]
            det.threshold = float(md["threshold"]); det.threshold2 = md.get("threshold2"); det.rule = md.get("rule", "tek")
            det.mode, det.mode_name = mode, md["ad"]
        else:
            det.mode, det.mode_name = None, ""
        return det

    def _stream(self, det, fe, x4, noise_ref):
        fr = stream(det, self.mics, x4, noise_ref=noise_ref, frontend=fe)
        for f, h in zip(fr, hits(fr, det, det.rule)):
            f["hit"] = h
        return fr

    def press(self, q):
        """Tek korna: 1 sn trafik + 1,2 sn korna + 1 sn trafik, 0,25 sn adımlı canlı akış (doğrulama deneyleriyle aynı)."""
        with self.lock:
            t_start = time.perf_counter()
            mid = q.get("model") or next(iter(self.manifests))
            m = self.manifests[mid]; det = self.det(mid, q.get("mode")); fe = m.get("frontend", "beam")
            seed = int(q["seed"]) if q.get("seed") not in (None, "") else int(np.random.SeedSequence().entropy % 1_000_000)
            rng = np.random.default_rng(seed)
            scene = A.make_scene(q["scene"])
            pos, d_real = A.source_position(scene, float(q["az"]), float(q["dist"]))
            rel = pos[:2] - scene.car_center[:2]
            true_az = float(np.degrees(np.arctan2(rel[1], rel[0])) % 360)
            k_h = int(rng.integers(len(self.horns))); h = self.horns[k_h]
            y = A.simulate(scene, self.mics, [(pos, h)], fs=SR)
            n = int(3.2 * SR); sig = np.zeros((4, n)); mm = min(n - SR, y.shape[1]); sig[:, SR:SR + mm] = y[:, :mm]
            noise = make_noise(scene, self.mics, rng, self.meta, n + SR)
            k = np.sqrt(np.mean(sig[:, SR:SR + len(h)] ** 2) / 10 ** (float(q["snr"]) / 10))
            x = sig + noise[:, SR:] * k
            ms_sim = (time.perf_counter() - t_start) * 1e3
            fr = self._stream(det, fe, x, noise[:, :SR] * k)
            horn_fr = [f for f in fr if f["t"] > 1.0 and f["t"] - 1 < 2.7]      # kornayı içeren pencereler
            hit_fr = [f for f in horn_fr if f["hit"]]
            hit = bool(hit_fr)
            est = circ_mean([f["est"] for f in hit_fr]) if hit else float(horn_fr[int(np.argmax([f["p"] for f in horn_fr]))]["est"])
            lvl = haptic.level_from_spl(20 * np.log10(audio.rms(x[:, SR:SR + len(h)].mean(0))))
            motors = haptic.motor_intensities(est, "ara", lvl) if hit else np.zeros(4)
            err = float(doa.ang_err(est, true_az))
            first = min((f["t"] for f in hit_fr), default=None)
            return dict(
                hit=hit, p=max(f["p"] for f in horn_fr), threshold=det.threshold, threshold2=det.threshold2, rule=det.rule, mode=det.mode, mode_name=det.mode_name,
                model=det.name, seed=seed, true_az=true_az, true_dist=float(d_real), est_az=est, doa_err=err,
                true_zone=ZONES[int(haptic.zone4(true_az))], est_zone=ZONES[int(haptic.zone4(est))],
                est_dir8=ZONES8[int(haptic.zone8(est))], zone_ok=bool(hit and haptic.zone4(est) == haptic.zone4(true_az)),
                motors=[float(v) for v in motors], n_win=len(horn_fr), n_hit=len(hit_fr),
                latency=None if first is None else round(first - 1.0, 2),
                ms_sim=ms_sim, ms_win=float(np.mean([f["ms"] for f in fr])), ms_total=(time.perf_counter() - t_start) * 1e3,
                frames=[dict(t=f["t"], p=f["p"], hit=f["hit"]) for f in fr], horn_t=[1.0, 1.0 + len(h) / SR],
                horn_clip=self.horn_names[k_h], audio=wav_b64(x[0]), audio_horn_start=1.0)

    def scenario(self, q):
        """15 sn senaryo: her basışta yeni rastgele gürültü (ve günlük koşulda yeni korna kayıtları ve mesafeler) ile canlı hesaplanır."""
        with self.lock:
            t_start = time.perf_counter()
            mid = q.get("model") or next(iter(self.manifests))
            m = self.manifests[mid]; det = self.det(mid, q.get("mode")); fe = m.get("frontend", "beam")
            cond = SCENARIOS[q.get("cond", "gunluk")]
            seed = int(q["seed"]) if q.get("seed") not in (None, "") else int(np.random.SeedSequence().entropy % 1_000_000)
            rng = np.random.default_rng(seed)
            scene = A.make_scene("sokak"); n = int(DUR * SR)
            sig = np.zeros((4, n)); truth = []; parts = []
            for i, (t0, az, d) in enumerate(EVENTS):
                if cond["dist"]:
                    d = float(rng.uniform(*cond["dist"])); kh = int(rng.integers(len(self.horns)))
                else:
                    kh = i % len(self.horns)                  # sabit sahnedeki korna kayıtları ve mesafeler
                h = self.horns[kh]
                p, _ = A.source_position(scene, az, d)
                y = A.simulate(scene, self.mics, [(p, h)], fs=SR)
                parts.append((int(t0 * SR), y, len(h)))
                truth.append(dict(t0=t0, t1=t0 + len(h) / SR, az=float(np.degrees(np.arctan2(p[1] - scene.car_center[1], p[0] - scene.car_center[0])) % 360),
                                  dist=float(d), clip=self.horn_names[kh]))
            noise = make_noise(scene, self.mics, rng, self.meta, n + SR)
            pn = np.mean(noise ** 2)
            for (s, y, L), tr in zip(parts, truth):
                mm = min(n - s, y.shape[1])
                if cond["dist"]:      # her korna kendi başına gürültüden snr dB güçlü
                    y = y * np.sqrt(pn * 10 ** (cond["snr"] / 10) / np.mean(y[:, :L] ** 2))
                sig[:, s:s + mm] += y[:, :mm]
            if not cond["dist"]:      # gürültü ilk kornanın gücüne göre (snr dB)
                s0 = parts[0][0]; ps = np.mean(sig[:, s0:s0 + SR] ** 2)
                noise = noise * np.sqrt(ps / 10 ** (cond["snr"] / 10) / pn)
            for (s, y, L), tr in zip(parts, truth):    # her kornanın gerçek SNR'ı (ekranda gösterilir)
                tr["snr_db"] = float(10 * np.log10(np.mean(sig[:, s:s + L] ** 2) / np.mean(noise[:, SR + s:SR + s + L] ** 2)))
            x = sig + noise[:, SR:]
            ms_sim = (time.perf_counter() - t_start) * 1e3
            fr = self._stream(det, fe, x, noise[:, :SR])
            ctrl = haptic.HapticController(mode="ara", threshold=0.5)
            frames = []
            for f in fr:
                w = x[:, int((f["t"] - 1) * SR):int(f["t"] * SR)]
                lvl = haptic.level_from_spl(20 * np.log10(audio.rms(w.mean(0))))
                mot = ctrl.update(f["t"], 1.0 if f["hit"] else 0.0, f["est"], lvl)
                frames.append(dict(t=f["t"], p=f["p"], hit=f["hit"], est_az=f["est"], motors=[float(v) for v in mot]))
            for tr in truth:          # olay tablosu (doğrulama deneyleriyle aynı pencere seçimi)
                sel = [f["est"] for f in fr if f["hit"] and f["t"] > tr["t0"] and f["t"] - 1 < tr["t1"] + 0.5]
                tr["hit"] = bool(sel)
                tr["est_az"] = circ_mean(sel) if sel else None
                tr["zone_ok"] = bool(sel and haptic.zone4(tr["est_az"]) == haptic.zone4(tr["az"]))
            fa = sum(1 for i, f in enumerate(fr) if f["hit"] and (i == 0 or not fr[i - 1]["hit"])
                     and not any(tr["t0"] < f["t"] and f["t"] - 1 < tr["t1"] + 0.5 for tr in truth))
            return dict(model=det.name, threshold=det.threshold, threshold2=det.threshold2, rule=det.rule, mode=det.mode, mode_name=det.mode_name,
                        cond=q.get("cond", "gunluk"), cond_name=cond["ad"], cond_text=cond["aciklama"], seed=seed,
                        truth=truth, frames=frames, duration=DUR, false_alarms=fa,
                        ms_sim=ms_sim, ms_win=float(np.mean([f["ms"] for f in fr])), n_win=len(fr),
                        ms_total=(time.perf_counter() - t_start) * 1e3, audio=wav_b64(x[0]))


def wav_b64(x, sr_out=16_000):
    y = soxr.resample(np.asarray(x, np.float64), SR, sr_out)
    y = y / (np.abs(y).max() + 1e-9) * 0.9
    b = io.BytesIO(); sf.write(b, y.astype(np.float32), sr_out, format="WAV", subtype="PCM_16")
    return base64.b64encode(b.getvalue()).decode()


ENGINE = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/config":
            return self._send(200, dict(
                models=[dict(id=m["id"], name=m["name"], description=m.get("description", ""),
                             modes=m.get("modes") or {}, default_mode=m.get("default_mode"),
                             threshold=ENGINE.det(m["id"]).threshold, threshold2=ENGINE.det(m["id"]).threshold2,
                             rule=ENGINE.det(m["id"]).rule) for m in ENGINE.manifests.values()],
                scenarios={k: dict(ad=v["ad"], aciklama=v["aciklama"]) for k, v in SCENARIOS.items()},
                validation=VALIDATION(),
                scenes={k: v for k, v in A.SCENES.items()},
                geometry=dict(sokak=dict(right=ENGINE_SCENE_Y("sokak")[0], left=ENGINE_SCENE_Y("sokak")[1]),
                              car=dict(length=A.CAR_LEN, width=A.CAR_WID),
                              mics=(ENGINE.mics[:2].T).tolist()),
                events=EVENTS))
        self._send(404, {"error": "yok"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0)); q = json.loads(self.rfile.read(n) or b"{}")
        try:
            if self.path == "/api/press":
                return self._send(200, ENGINE.press(q))
            if self.path == "/api/scenario":
                return self._send(200, ENGINE.scenario(q))
        except Exception as e:      # hatayı arayüzde göster, sunucu düşmesin
            return self._send(500, {"error": f"{type(e).__name__}: {e}"})
        self._send(404, {"error": "yok"})


def VALIDATION():
    """Demo dışı rastgele denemelerin özeti (python -m src.eval_live_v3); yoksa boş."""
    f = C.ROOT / "results_v3" / "esik_secimi.json"
    return json.loads(f.read_text(encoding="utf-8")).get("ekran", {}) if f.exists() else {}


def ENGINE_SCENE_Y(name):
    sc = A.make_scene(name)
    return float(sc.car_center[1]), float(sc.room_dim[1] - sc.car_center[1])   # sağdaki ve soldaki binaya uzaklık


def main(port=8765, open_browser=True):
    global ENGINE
    import torch
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    print("Korna Yönü Asistanı hazırlanıyor (ilk açılış ~10-20 sn)...", flush=True)
    ENGINE = Engine()
    for mid in ENGINE.manifests:     # modelleri önceden yükle, ilk basış beklemesin
        ENGINE.det(mid)
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"Hazır: {url}  (kapatmak için bu pencerede Ctrl+C)", flush=True)
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    import sys
    main(open_browser="--no-browser" not in sys.argv)
