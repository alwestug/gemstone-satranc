# Eğitim hattı — Stockfish öğretmeninden damıtma

Bu klasör, karta giden ağın **nasıl üretildiğini** gösterir. Kart üzerinde bu
betikler çalışmaz; yalnızca geliştirme makinesinde (CPU yeterli) çalışır.

## Neden damıtma?

Stockfish güçlü ama **GPL-3.0** ve **NPU'da çalışmaz**. Karta konması hem lisans
hem hızlandırıcı açısından uygun değil. Bu yüzden Stockfish yalnızca **etiket
üretici** olarak kullanılır; karta onun bilgisini taşıyan küçük bir ağ gider.

## Hattın tamamı

```bash
# 1) Pozisyon havuzu (rastgele oyunlar, yasal ve dengeli pozisyonlar)
python training/pozisyon_uret.py --oyun 4000 --cikti veri/pozisyonlar.jsonl

# 2) Stockfish etiketleri (öğretmen)
python training/etiketle.py \
  --stockfish /yol/stockfish \
  --derinlik 10 \
  --girdi veri/pozisyonlar.jsonl \
  --cikti veri/etiketler.npz

# 3) Damıtma eğitimi (CPU'da ~1 M parametre)
python training/distil.py --etiketler veri/etiketler.npz --cikti model/dsa.pt

# 4) ONNX + INT8 (kart biçimi)
python training/onnx_aktar.py --agirlik model/dsa.pt --etiketler veri/etiketler.npz

# 5) Jüri test seti (oyun bazında ayrık, Stockfish etiketli)
python training/test_seti_olustur.py --etiketler veri/etiketler.npz \
  --cikti test-seti/pozisyonlar.jsonl --adet 500

# 6) Ölçüm
python -m chesscoach.dsa_olcum --model-dizini model --test-seti test-seti
```

## Ayrım kuralı (veri sızıntısı yok)

Eğitim / doğrulama / test ayrımı **oyun kimliğine** göre yapılır (`_ayir`,
`distil.py`). Aynı oyunun iki karesi iki kümede birden bulunmaz. `test-seti/`
bu ayrımın test diliminden üretilir; eğitimde görülmemiştir.

## Kodlama

- Girdi: `18 × 8 × 8` float32 — 12 taş düzlemi, sıra, 4 rok hakkı, geçerken alma.
- Gövde: 40 → 80 → 80 kanal (3×3 evrişim + BatchNorm + ReLU), 1 775 000 parametre.
- Çıktı: `value` (tanh, ±1200 cp'ye kırpılmış hedef / 1200),
  `from_logits` (64), `to_logits` (64), `promo_logits` (5).
- Değer **sıradaki oyuncunun** bakışındandır (Stockfish cp'si beyaz bakışındadır;
  siyah sırasındayken işareti çevrilir). Bu, arayüzdeki `Analysis.score_cp`
  sözleşmesiyle aynıdır.
- Politika **çarpanlara ayrılmıştır**: 64×64×5 yerine 64+64+5. Kartta çıkış
  tensörü ~40 kat küçülür; yasallık maskesi çıkarımda uygulanır.

## Dürüstlük notları

- Etiketler **Stockfish 19**, `Threads=1`, derinlik 10 ile üretilir; aynı betik
  farklı derinlikte farklı sonuç verir. README'de derinlik yazılır.
- Eğitim sırasında izlenen "top-1" yaklaşıktır (yasal maske yok). Gerçek metrik
  `dsa_olcum` içinde **yasal maske ile** hesaplanır.
- Ağ, Stockfish'in yerini tutmaz; onun öğrenilebilir kısmını taşır. Bu, README'de
  açıkça yazılır.
