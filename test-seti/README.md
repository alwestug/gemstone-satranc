# Test seti

Bu klasör iki ayrı test kümesi içerir. İkisi de **eğitimde kullanılmamıştır**.

## 1. `pozisyonlar.jsonl` — DSA (damıtılmış ağ) testi

500 satır, her satırda bir satranç pozisyonu ve Stockfish'in (derinlik 10) en iyi
hamlesi:

```json
{"fen": "rqbk1b2/... w K - 1 20", "en_iyi_hamle": "e6e7", "cp": 780, "oyun": 50}
```

| Alan | Anlam |
|---|---|
| `fen` | Pozisyon (sıradaki oyuncu FEN içinde) |
| `en_iyi_hamle` | Stockfish 19'un derinlik 10'daki en iyi hamlesi (UCI) |
| `cp` | Değerlendirme, **beyaz** bakışından santipiyon (mate ±10000) |
| `oyun` | Pozisyonun geldiği oyun kimliği |

**Ayrım kuralı:** Ayrım oyun kimliğine göredir; aynı oyunun hiçbir karesi
eğitim kümesinde yoktur (`training/distil.py` içindeki `_ayir`). Bu dosya
`training/test_seti_olustur.py` ile test diliminden üretilmiştir.

`degerlendir.sh` bu dosyayı `model/dsa.onnx` ile ölçer ve
`metrik_adi: top1_hamle_uyumu` yazan `sonuc.json` üretir.

## 2. `goruntuler/` — taş tanıma testi

13 sınıf × 38 = 494 sentetik kare (`siniflar.txt` sınıf listesini verir).
Taş tanıma CNN'ini (`model/chess_cnn.npz`) ölçer;
`python -m chesscoach evaluate --test-dir test-seti` ile çalıştırılır.
