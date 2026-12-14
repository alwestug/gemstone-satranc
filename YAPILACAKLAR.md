# Yapılacaklar

Son güncelleme: 2026-12-13 (DSA yönüne geçiş)

## Karar

Takım lideri satranç uygulamasının **yarışma temasına uygun olmadığını** söyledi.
Stockfish'ı olduğu gibi karta koymak da uygun değil (MIT/LICENSE çatışması + NPU'nun
boş kalması). Bu yüzden proje **DSA — Damıtılmış Satranç Ağı** olarak yeniden
çerçevelendi:

> Stockfish yalnızca **öğretmen**; karta onun bilgisini taşıyan ~1 M parametreli
> INT8 ağ gidiyor. Ağ NPU'da (TIDL) tek ileri geçişte çalışıyor, arama yapmıyor.

## Tamamlananlar

- [x] Kamera → perspektif → 64 kare → CNN → yasal hamle → Türkçe öneri boru hattı.
- [x] Flask + MJPEG arayüzü, kalibrasyon, taş toplama, tahta düzenleyici, demo.
- [x] Taş tanıma CNN'i eğitildi; test setinde %97,57 (494 sentetik kare).
- [x] `degerlendir.sh`, `kurulum.sh`, `baslat.bat`, yarışma README'si, SVG şemalar.
- [x] `olcum/kontrol.py` denetimi hatasız; 41 birim testi + `selftest` geçiyor.
- [x] **DSA kodlama katmanı** (`src/chesscoach/dsa.py`): 18×8×8 giriş, çarpanlara
      ayrılmış politika (from×to×terfi), yasal maske, ONNX Runtime (TIDL→CPU).
- [x] **Eğitim hattı**: `training/pozisyon_uret.py`, `etiketle.py` (Stockfish),
      `distil.py`, `onnx_aktar.py`, `test_seti_olustur.py`, `birlestir.py`.
- [x] **Ölçüm**: `src/chesscoach/dsa_olcum.py` → `sonuc.json`
      (`metrik_adi`: `top1_hamle_uyumu`).
- [x] `degerlendir.sh`, DSA modeli varsa onu ölçecek şekilde güncellendi.
- [x] Koç, öneriyi DSA'dan üretiyor; model yoksa alfa-beta'ya düşüyor.

## Kalanlar (teslimden önce)

### 1. Model ve ölçüm (bu makinede) — TAMAM

- [x] 210 310 pozisyonu Stockfish 19 (derinlik 10) ile etiketle (8 paralel dilim, ~10 dk).
- [x] Damıtma eğitimi; `model/dsa.pt`, `model/dsa.onnx`, `model/dsa_meta.json`.
- [x] `test-seti/pozisyonlar.jsonl` (500, oyun bazında ayrık) üret.
- [x] `python -m chesscoach.dsa_olcum` ile `sonuc.json`: top-1 **0,364** (rastgele 0,050),
      top-3 0,598, gecikme p50 0,27 ms, INT8 1,16 MB.
- [x] 49 birim testi + `selftest` 10/10 (yeni DSA kontrolü dahil).

### 2. Kart üzerinde doğrulama

- [ ] O1'de `TIDLExecutionProvider` ile `degerlendir.sh`; p50/p95/FPS ölç.
- [ ] INT8 kalibrasyon kaybını FP32 ile karşılaştır (top-1 farkı).
- [ ] `sudo python3 olcum/calistir.py --takim <takim-adi>` akışını dene.

### 3. Gerçek veri (taş tanıma)

- [ ] Fiziksel taşlarla sınıf başına 20–30 kare topla; tanıma modelini yenile.
- [ ] `test-seti/goruntuler/` gerçek fotoğraflarla güncelle.

### 4. Demo videosu

- [ ] 30–90 sn, kesintisiz: kamera → tahta → DSA önerisi → `sonuc.json`.
- [ ] Stockfish'in repoda **çalışmadığını** göster (yalnızca eğitimde kullanıldı).

### 5. Teslim

- [ ] Takım adı, kaptan, üyeler; LICENSE Copyright satırı.
- [ ] Fork + `takimlar/<takim-adi>/` + `kontrol.py`.
- [ ] `pytest -q` ve `selftest` son kez.
- [ ] Repoda kişisel veri/anahtar yok.

## Açık sorular

1. **Fair-play algısı:** Liderin itirazı sürüyor mu? README'de "eğitim/analiz" çerçevesi yeterli mi?
2. **Kart erişimi:** Uzaktan erişim başvurusu yapıldı mı? (kaptan `support@t3gemstone.org`'a yazacak)
3. **Takım bilgileri:** `Varsayılan Proje/takim/` paketi dolduruldu mu?
4. **PGN/veri lisansı:** Pozisyonlar kendi üretimimiz (rastgele oyun) — lisans sorunu yok.
