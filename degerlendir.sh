#!/usr/bin/env bash
# Satranç Koçu — değerlendirme betiği.
# Jüri Heyeti bu betiği takım klasöründe çalıştırır (olcum/calistir.py).
# Test setini sınıflandırır ve $CIKTI_DIZINI/sonuc.json dosyasını yazar.
#
# Ortam değişkenleri:
#   TAKIM_DIZINI   takım klasörünün çalışma kopyası (betik bu klasörde başlar)
#   TEST_SETI      test-seti/ klasörünün yolu
#   CIKTI_DIZINI   sonuçların yazılacağı klasör
set -euo pipefail

BETIK_DIZINI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TAKIM_DIZINI="${TAKIM_DIZINI:-$BETIK_DIZINI}"
TEST_SETI="${TEST_SETI:-$TAKIM_DIZINI/test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-$TAKIM_DIZINI/cikti}"

# Kart üzerindeki TIDL/onnxruntime ortamı varsa etkinleştir (yoksa atla).
if [ -f /opt/t3-edgeai-env ]; then
  # shellcheck disable=SC1091
  . /opt/t3-edgeai-env || true
fi

export PYTHONPATH="$TAKIM_DIZINI/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONIOENCODING=utf-8
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
mkdir -p "$CIKTI_DIZINI"

echo "Satranç Koçu değerlendirmesi"
echo "  takım   : $TAKIM_DIZINI"
echo "  test    : $TEST_SETI"
echo "  çıktı   : $CIKTI_DIZINI"

if [ -f "$TAKIM_DIZINI/model/dsa.onnx" ]; then
  echo "  ölçüm   : DSA (Stockfish öğretmeninden damıtılmış ağ)"
  python3 -m chesscoach.dsa_olcum \
    --model-dizini "$TAKIM_DIZINI/model" \
    --test-seti "$TEST_SETI" \
    --cikti "$CIKTI_DIZINI/sonuc.json"
else
  echo "  ölçüm   : taş tanıma (DSA modeli yok)"
  python3 -m chesscoach evaluate --test-dir "$TEST_SETI" --output "$CIKTI_DIZINI"
fi

# Zorunlu alanları doğrula; eksikse betiği hata ile bitir.
python3 - "$CIKTI_DIZINI/sonuc.json" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.is_file():
    raise SystemExit(f"sonuc.json yazılmadı: {path}")
data = json.loads(path.read_text(encoding="utf-8"))
for anahtar in ("metrik_adi", "metrik_degeri"):
    if anahtar not in data:
        raise SystemExit(f"sonuc.json içinde {anahtar} yok")
print(f"sonuc.json hazır: {data['metrik_adi']} = {data['metrik_degeri']}")
PY
