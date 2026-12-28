#!/bin/bash
# Korna Yönü Asistanı — Mac'te çift tıklayınca açılır (ilk seferde: sağ tık > Aç).
cd "$(dirname "$0")" || exit 1
if [ ! -f .venv/bin/activate ]; then
  PY=""
  for p in python3.12 python3.13 python3.11 python3.10 python3; do
    if command -v "$p" >/dev/null 2>&1 && "$p" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then PY="$p"; break; fi
  done
  if [ -z "$PY" ]; then
    echo "Python 3.10 veya üstü bulunamadı. https://www.python.org/downloads/ adresinden kurup yeniden deneyin."
    exit 1
  fi
  "$PY" -m venv .venv || exit 1
fi
source .venv/bin/activate
python -c "import torchaudio, torchvision, pyroomacoustics, librosa, requests" 2>/dev/null || {
  echo "Gerekli paketler kuruluyor (yalnızca ilk seferde, birkaç dakika)..."
  python -m pip install -r requirements.txt || exit 1
}
python -m src.veri_indir || exit 1
python -m src.app "$@"
