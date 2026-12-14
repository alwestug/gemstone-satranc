# Satranç Koçu — Damıtılmış Satranç Ağı (DSA)

Fiziksel satranç tahtasını kameradan okuyup, sıra sizdeyken en iyi hamleyi gerekçesiyle öneren; öneriyi **Stockfish'ten damıtılmış küçük bir sinir ağıyla, T3 Gemstone O1'in hızlandırıcısında** üreten uçta yapay zekâ uygulaması.

## Problem ve kullanım senaryosu

Satranç öğrenen oyuncular "şimdi ne oynamalıyım?" sorusunun cevabını genellikle ekran başındaki bir motordan alır. Bu, oyunu ekrana bağımlı hâle getirir ve güçlü motorlar (Stockfish gibi) masaüstü sınıfı CPU ister. Satranç Koçu gerçek bir tahtayı kamerayla izler; rakip hamlesini görür, konumu yasal hamlelerle eşleştirir ve sıra size geldiğinde öneriyi tahtanın üzerinde oku ve arayüzde Türkçe gerekçesiyle gösterir.

Uygulama eğitim, analiz ve erişilebilirlik amaçlıdır. Canlı veya dereceli çevrimiçi maçlarda dış yardım almak platform kurallarına ve fair-play ilkesine aykırıdır; bu araç bunun için tasarlanmamıştır.

**Uçta çalışma gerekçesi:** kamera görüntüsü sürekli akar ve öneri saniyeler içinde gelmelidir. Bulut bağlantısı olmadan, gecikmesiz ve gizliliği koruyan bir antrenör için çıkarımın tamamı T3 Gemstone O1 üzerinde yapılır; görüntü ve oyun kaydı cihazdan çıkmaz.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (referans yazılım: T3 Gemstone OS Minimal v2026.1, `t3-gem-o1-edgeai 11.0`).
- **Kamera:** USB UVC kamera (geliştirmede 1280×720). Karta USB üzerinden bağlanır; MIPI CSI kamera aynı OpenCV arayüzüyle kullanılabilir.
- **Tahta:** Standart turnuva tahtası ve taşları; kamera tahtayı üstten ya da hafif eğik görecek şekilde sabitlenir.
- **Arayüz:** Kart üzerindeki yerel web sunucusuna aynı ağdaki telefon/tablet/bilgisayardan bağlanılır. Kart üzerinde grafik kütüphanesi gerekmez.

![Düzenek](docs/duzenek.svg)

Sistem akışı: kamera → tahta köşeleri ve perspektif düzeltme → 64 kare → taş sınıflandırma → yasal hamle çıkarımı → **DSA (NPU)** → Türkçe öneri ve ok.

![Sistem mimarisi](docs/mimari.svg)

Arayüzün masaüstü görünümü (demo kaynağı; kamera bağlandığında aynı ekran canlı görüntüyü gösterir):

![Arayüz](docs/arayuz.png)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

```bash
# Kurulum (requirements.txt, apt.txt ve varsa model dosyaları)
bash kurulum.sh

# Uygulamayı çalıştırma (kart üzerinde, ağdan erişilebilir)
PYTHONPATH=src python3 -m chesscoach run --host 0.0.0.0 --port 8765 --no-open

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim satranc-kocu
```

Masaüstünde (Windows) geliştirme için `baslat.bat` çift tıklanır; tarayıcı `http://127.0.0.1:8765/` adresinde açılır. Kamera yoksa **Ayarlar → Kaynak → Demo tahtası** seçilerek tüm akış denenebilir.

Kurulumdan sonra uygulama internet bağlantısı olmadan çalışır; model dosyaları repodadır.

## Model

- **Mimari:** İki ayrı ağ, tek boru hattı.
  1. **Taş tanıma:** 4 evrişim katmanlı küçük CNN (64×64 RGB → 13 sınıf, ≈9 bin parametre).
  2. **DSA (öneri):** 3 evrişim (32→64→64 kanal) + 1 gizli katman (18×8×8 → 256), **1,14 M parametre**. Çıkışlar: `value` (değerlendirme), `from_logits`/`to_logits`/`promo_logits` (hamle).
- **Model biçimi:** DSA `model/dsa.onnx` (**INT8**, QDQ nicemleme). Taş tanıma `model/chess_cnn.npz`; `onnx` bulunan ortamda ONNX'e çevrilebilir.
- **Model dosyaları:** `model/dsa.onnx` (kartta çalışan INT8 ağ), `model/dsa_meta.json` (eğitim/ölçüm künyesi), `model/chess_cnn.npz`, `model/model.json`. Yeniden eğitim ağırlığı (`dsa.pt`) repoda tutulmaz; `training/` hattıyla üretilir.
- **Görev türü:** satranç pozisyonundan hamle önerisi (politika + değerlendirme regresyonu) ve 64 kare taş sınıflandırma.
- **Başarım metriği ve gerekçesi:** **Top-1 hamle uyumu** — ağın önerdiği hamlenin, Stockfish'in (derinlik 10) en iyi hamlesiyle aynı olma oranı. Bu metrik doğrudan "öğretmeni ne kadar taklit etti" sorusunu ölçer ve tekrarlanabilir. İkincil: top-3 uyum, değerlendirme MAE (cp), p95 gecikme.
- **Eğitim verisi:** Pozisyonlar bu proje için üretildi (rastgele oyunlar; `training/pozisyon_uret.py`); etiketler **Stockfish 19** ile `training/etiketle.py` üzerinden, `Threads=1`, derinlik 10'da üretildi. Dış veri seti kullanılmadı.
- **Test verisi:** `test-seti/pozisyonlar.jsonl` — 500 pozisyon, **oyun bazında ayrık** (aynı oyunun karesi eğitimde yok), Stockfish etiketli. Taş tanıma için `test-seti/goruntuler/` (494 sentetik kare) ayrıca durur.
- **Eğitim süreci:** PyTorch CPU; 189 339 eğitim pozisyonu (210 310'un %90'ı; kalanı doğrulama/test), 14 tur, batch 512, cosine LR. Betikler `training/` altındadır. Damıtma: değerlendirme MSE + from/to çapraz entropi + terfi.
- **Hızlandırıcıya derleme:** ONNX sabit şekilli (`1×18×8×8`), `onnxruntime` + `TIDLExecutionProvider` ile doğrudan yüklenir; ayrı derleme adımı yok.
- **Hızlandırıcıda / CPU'da çalışan kısım:** DSA'nın tamamı (3 evrişim + tam bağlı katmanlar) hızlandırıcıda; perspektif düzeltme, taş tanıma, **yasal hamle maskesi** ve arayüz CPU'da. Harici hızlandırıcı/bulut yok.
- **Hazır model kullanıldıysa:** Hazır model yok. **Öğretmen** Stockfish 19 (GPL-3.0) yalnızca eğitim sırasında etiket üretici olarak kullanıldı; repoda çalıştırılmaz, dağıtılmaz.

## Sonuçlar

`degerlendir.sh` ile `test-seti/` üzerinde elde edilen sonuçlar (`sonuc.json`):

| | Değer |
|---|---|
| Top-1 hamle uyumu (DSA, INT8) | **0,364** (182/500) |
| Top-1 hamle uyumu (FP32, karşılaştırma) | 0,372 — nicemleme kaybı **0,8 puan** |
| Rastgele seçim tabanı | 0,050 (≈ 20 yasal hamleden biri) |
| Top-3 hamle uyumu | 0,598 |
| Değerlendirme MAE | 494 cp (sabit 0 tahmini: 619 cp) |
| Gecikme p50 / p95 | 0,27 / 0,31 ms |
| Tahta/sn (masaüstü CPU) | ≈ 3 650 |
| Model boyutu | 1,16 MB (FP32: 4,58 MB) |
| Taş tanıma doğruluğu | 0,9757 (482/494) |

Yorum: Ağ, yasal hamle sayısına göre rastgele seçimin **7 katı** isabet ediyor; yani
Stockfish'in hamle tercihlerini gerçekten öğrenmiş durumda. Buna karşılık skor
(değer) başlığı hâlâ zayıf: ±1200 cp aralığında ortalama 494 cp hata, hiçbir şey
öngörmeyen "0 cp" tahmininden yalnızca %20 iyi. Bu yüzden arayüzde puan göstergesi
"yaklaşık" olarak sunulur; hamle önerisi ise politika başlığından gelir.

Ölçümler masaüstü CPU'da alınmıştır; kart üzerindeki TIDL/CPU ölçümleri aynı
`degerlendir.sh` komutuyla yenilenecektir.

## Tarayıcı demosu (kurulumsuz)

`docs/demo/index.html`, ağırlıkları yanındaki `agirliklar.js` dosyasından yükleyen
bir tarayıcı uygulamasıdır: sunucu, kurulum ve internet gerekmez. `training/demo_birlestir.py`
aynı uygulamayı ağırlıkları içine gömerek tek dosyaya (`docs/demo/satranc-kocu-demo.html`)
paketler; bu dosya doğrudan e-postayla gönderilebilir. Kamera tahtaya tutulur, dört köşe
işaretlenir; uygulama 64 kareyi kendi taş tanıma ağıyla okur, yasal hamleleri üretir ve
DSA'nın önerisini fotoğrafın üzerine okla çizer. Fotoğraf da yüklenebilir; hatalı kareler
tıklanarak düzeltilir. **JSON indir**, seçilen fotoğrafı FEN ve öneriyle birlikte kaydeder —
gerçek taş fotoğraflarından etiketli veri toplamak için kullanılır.

```bash
python training/tarayici_aktar.py     # model → docs/demo/agirliklar.js
python training/demo_birlestir.py     # tek dosya → docs/demo/satranc-kocu-demo.html
```

Tarayıcıda çıkarım saf JavaScript'tir; DSA ağırlıkları FP32'dir (karttaki INT8 ONNX ile
küçük farklar olabilir). Taş tanıma ağı sentetik karelerle eğitildiği için farklı taş
takımlarında yanılabilir; bu yüzden kare düzeltme ve JSON kaydı vardır. Ayrıntı:
[`docs/demo/README.md`](docs/demo/README.md).

## Demo videosu

Demo videosu henüz çekilmedi. 30–90 saniyelik, kesintisiz çekimde şunlar gösterilecek: kart ve düzenek → kamera → tahta tanıma → DSA önerisi → `degerlendir.sh` ve `sonuc.json`. Bağlantı buraya eklenecektir.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Tahta/kare geometrisi ve yasal hamle çıkarımı yaklaşımı, yazarın MIT lisanslı `chess-vision` denemesinden uyarlanmıştır. Kamera okuma, koç durum makinesi, web arayüzü, **Stockfish'ten damıtma hattı**, çarpanlara ayrılmış politika başlığı, INT8 ONNX ihracı ve yarışma paketlemesi bu çalışma kapsamında yazılmıştır.

**Özgün katkı:** Stockfish'in derin aramasını **aramayan** küçük bir ağa sıkıştırmak; politika çıkışını **from × to × terfi** olarak çarpanlara ayırıp yasallık maskesiyle birleştirmek (çıkış tensörü ~40× küçük); ağı O1'in TIDL hızlandırıcısına INT8 olarak taşımak.

## Kullanılan yapay zekâ araçları

Geliştirmede OpenCode tabanlı yapay zekâ asistanı kullanıldı: kod ve test taslakları, Türkçe dokümantasyon, hata ayıklama. Tasarım kararları, veri üretimi ve nihai doğrulama ekip tarafından yapılır. Kaynak uydurulmamış; doğrulanamayan bilgiler metinde belirtilmemiştir.

## Takım ve lisans

- **Takım:** satranc-kocu (geçici)
- **Takım Kaptanı:** [DOLDUR]
- **Üyeler:** [DOLDUR]
- **Danışman:** [DOLDUR]
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın (MIT).
- **Üçüncü taraf model, veri seti ve kütüphaneler:**

  | Bileşen | Kaynak | Lisans | Kullanım |
  |---|---|---|---|
  | Stockfish 19 | official-stockfish/Stockfish | GPL-3.0 | Yalnızca eğitimde etiket üretici; repoda yok |
  | python-chess | niklasf/python-chess | GPL-3.0 | Bağımlılık (kütüphane) |
  | PyTorch | pytorch/pytorch | BSD-3-Clause | Yalnızca eğitim |
  | ONNX Runtime | microsoft/onnxruntime | MIT | Çıkarım (kartta TIDL) |
  | OpenCV | opencv/opencv | Apache-2.0 | Görüntü işleme |
  | Flask | pallets/flask | BSD-3-Clause | Arayüz |
  | NumPy, Pillow, mss | — | BSD / HPND / MIT | Yardımcı |

  Taş görselleri Unicode satranç sembollerinden üretilmiştir; hazır model veya dış veri seti kullanılmamıştır.
