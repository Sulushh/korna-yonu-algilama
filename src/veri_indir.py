"""ESC-50 ses veri setini (yaklaşık 600 MB) indirip data/ESC-50 klasörüne açar. Veri zaten varsa hiçbir şey yapmaz.

  python -m src.veri_indir
"""
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import requests

URL = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"
HEDEF = Path(__file__).resolve().parent.parent / "data" / "ESC-50"


def hazir():
    return (HEDEF / "meta" / "esc50.csv").exists() and len(list((HEDEF / "audio").glob("*.wav"))) == 2000


def main():
    if hazir():
        return
    if HEDEF.exists():
        sys.exit(f"{HEDEF} klasörü var ama eksik görünüyor. Klasörü silip komutu yeniden çalıştırın.")
    HEDEF.parent.mkdir(parents=True, exist_ok=True)
    print("ESC-50 ses veri seti indiriliyor (yaklaşık 600 MB, yalnızca ilk seferde)...", flush=True)
    with tempfile.TemporaryDirectory(dir=HEDEF.parent) as gecici:
        arsiv = Path(gecici) / "esc50.zip"
        with requests.get(URL, stream=True, timeout=60) as r, open(arsiv, "wb") as f:
            r.raise_for_status()
            indirilen, son = 0, 0
            for blok in r.iter_content(1 << 20):
                f.write(blok); indirilen += len(blok)
                if indirilen - son >= 50 << 20:
                    son = indirilen; print(f"  {indirilen >> 20} MB", flush=True)
        print("Arşiv açılıyor...", flush=True)
        with zipfile.ZipFile(arsiv) as z:
            z.extractall(gecici)
        shutil.move(str(Path(gecici) / "ESC-50-master"), str(HEDEF))
    if not hazir():
        sys.exit("İndirme eksik kaldı. data/ESC-50 klasörünü silip yeniden deneyin.")
    print("Veri seti hazır.", flush=True)


if __name__ == "__main__":
    main()
