#!/usr/bin/env bash
# Satranç Koçu — kurulum betiği.
# Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0
# İnternet yalnızca bu kurulum sırasında gerekir; uygulama çevrimdışı çalışır.
set -euo pipefail

BETIK_DIZINI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$BETIK_DIZINI"

PYTHON="${PYTHON:-python3}"
echo "Python: $($PYTHON --version)"

# apt.txt boşsa (yalnızca yorum satırları) sistem paketi kurulmaz.
if grep -qE '^[a-z0-9]' apt.txt 2>/dev/null; then
  echo "Sistem paketleri kuruluyor…"
  sudo apt-get update
  sudo apt-get install -y $(grep -E '^[a-z0-9]' apt.txt | cut -d= -f1)
fi

echo "Python bağımlılıkları kuruluyor…"
"$PYTHON" -m pip install --upgrade pip
"$PYTHON" -m pip install -r requirements.txt

if [ -f model/dsa.onnx ]; then
  echo "DSA ağı hazır: model/dsa.onnx (INT8; kartta TIDL sağlayıcısıyla yüklenir)"
else
  echo "UYARI: model/dsa.onnx yok; öneriler alfa-beta motorundan gelir."
fi

if [ -d model ] && [ -f model/chess_cnn.onnx ]; then
  echo "ONNX modeli hazır: model/chess_cnn.onnx"
elif [ -f model/chess_cnn.npz ]; then
  echo "NumPy CNN modeli hazır: model/chess_cnn.npz (ONNX gerekmez)"
else
  echo "UYARI: taş tanıma modeli yok; şablon bankasıyla çalışılır."
fi

echo
echo "Kurulum tamam. Uygulamayı başlatmak için:"
echo "  PYTHONPATH=src $PYTHON -m chesscoach run --host 0.0.0.0 --port 8765 --no-open"
