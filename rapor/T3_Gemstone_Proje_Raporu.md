# T3 Gemstone Edge AI — Satranç Koçu

**Kameradan gerçek satranç tahtasını okuyan, Stockfish'ten damıtılmış INT8 ağ ile hamle öneren uçta yapay zekâ sistemi**

*Proje Raporu · 14 Aralık 2026*

## 1. Yönetici özeti

Satranç Koçu, fiziksel bir satranç tahtasını USB kamerayla izleyen, taşları tanıyan, konumu yasal hamlelerle takip eden ve sıra kullanıcıya geldiğinde en iyi hamleyi Türkçe gerekçesiyle öneren bir uçta yapay zekâ uygulamasıdır. Öneri, Stockfish 19'un derinlik-10 analizinden **damıtılmış** 1,14 milyon parametreli küçük bir sinir ağından (DSA) gelir. Stockfish'in kendisi karta konmaz; yalnızca eğitim sırasında öğretmen olarak kullanılır.

Projenin çıkış noktası, güçlü satranç motorlarının masaüstü sınıfı donanım ve sürekli ekran bağlantısı gerektirmesidir. Hedef, kamera girdisiyle çalışan, internet olmadan ve görüntüyü cihazdan çıkarmadan öneri üreten bir antrenör geliştirmektir. Bu kapsamda iki ağ tek bir boru hattında birleştirildi: taş tanıma için küçük bir CNN, hamle önerisi için Stockfish'ten damıtılmış bir politika/değer ağı.

**Öne çıkan sonuçlar**

- DSA **INT8** model boyutu **1,16 MB** (FP32: 4,58 MB); tek ileri geçiş, arama yok.
- Masaüstü CPU'da gecikme **p50 0,27 ms / p95 0,31 ms** (yaklaşık 3.650 tahta/sn).
- 500 pozisyonluk, oyun bazında ayrık testte **top-1 hamle uyumu %36,4**; rastgele seçim tabanı %5,0 — yaklaşık **7 kat**.
- Taş tanıma: 494 sentetik karede **%97,57** doğruluk (482/494).
- Kurulumsuz tarayıcı demosu: tek dosya, 6,2 MB; kamera veya fotoğraftan tahtayı okuyup öneriyi okla gösteriyor.
- 49 birim testi ve 10/10 `selftest` geçiyor; yarışma uyum denetimi (`olcum/kontrol.py`) hatasız.

**Dürüst sınırlar:** Fiziksel T3 Gemstone O1 kartı henüz elimizde olmadığı için TIDL ölçümü yapılamadı; tüm sayılar masaüstü CPU'da alındı. Taş tanıma ağı sentetik karelerle eğitildi; farklı taş takımlarında yanılabildiği için gerçek fotoğraflarla iyileştirme planlandı. Değer (skor) başlığı zayıf: ortalama 494 cp hata, sabit "0 cp" tahmininden yalnızca %20 iyi. Bu yüzden arayüzde puan "yaklaşık" olarak sunulur; hamle önerisi politika başlığından gelir.

## 2. Problem ve hedef

Satranç öğrenen oyuncular "şimdi ne oynamalıyım?" sorusunun yanıtını genellikle ekran başındaki bir motordan alır. Bu, oyunu ekrana bağımlı hâle getirir; güçlü motorlar masaüstü sınıfı işlemci ister ve bulut çözümleri gecikme ile gizlilik sorunları doğurur. Kamera görüntüsü sürekli aktığı için önerinin saniyeler içinde, çevrimdışı ve cihaz üzerinde üretilmesi gerekir.

Bu nedenle projenin hedefi şu şekilde tanımlandı:

1. Gerçek bir tahtayı ve gerçek taşları kameradan tanımak.
2. Tek bir fotoğrafta yanılabilecek tanımayı, yasal hamle bilgisiyle takip ederek düzeltmek.
3. Öneriyi, kartın hızlandırıcısında çalışabilecek kadar küçük ve hızlı bir ağdan üretmek.
4. Çıktıyı Türkçe, tahta üzerinde ve anlaşılır biçimde sunmak.

**Etik çerçeve:** Uygulama eğitim, analiz ve erişilebilirlik amaçlıdır. Canlı veya dereceli çevrimiçi maçlarda dış yardım almak platform kurallarına ve fair-play ilkesine aykırıdır; araç bu amaçla tasarlanmamıştır. Kamera görüntüsü ve oyun kaydı cihazdan çıkmaz.

## 3. Sistem mimarisi

<!--MIMARI-->

Sistem akışı: kamera → tahta köşeleri ve perspektif düzeltme → 64 kare → taş sınıflandırma → yasal hamle çıkarımı → DSA → Türkçe öneri ve tahta üzerinde ok.

| Bileşen | Nerede çalışır | Görev |
|---|---|---|
| Perspektif düzeltme | CPU | 4 köşeden homografi; tahtayı 8×8 ızgaraya böler |
| Taş tanıma CNN | CPU | 64×64 RGB kareyi 13 sınıftan birine atar |
| Yasal hamle üretimi | CPU | python-chess; tarayıcı demosunda saf JavaScript |
| DSA (politika + değer) | **NPU (TIDL)** hedefi | 18×8×8 girdiden hamle ve değerlendirme üretir |
| Arayüz | Karttaki yerel sunucu | MJPEG görüntü, 2B tahta, Türkçe öneri, ok |

<!--ARAYUZ-->

Uygulama, kart üzerindeki yerel web sunucusuna aynı ağdaki telefon, tablet veya bilgisayardan bağlanılarak kullanılır; kart üzerinde grafik kütüphanesi gerekmez. Harici hızlandırıcı, bulut veya internet bağlantısı kullanılmaz.

## 4. Tahtayı görme ve taş tanıma

Kamera görüntüsünde tahtanın dört köşesi belirlenir; homografi ile perspektif düzeltilir ve tahta 8×8 ızgaraya bölünür. Her kare 64×64 piksele getirilip normalize edilir ve küçük bir CNN'e verilir.

- **Model:** 4 evrişim katmanı + tam bağlı katman; **12.245 parametre**, 13 sınıf (boş, altı beyaz taş, altı siyah taş).
- **Eğitim verisi:** sınıf başına 100 sentetik kare; parlaklık, gürültü, döndürme, ölçek ve perspektif çeşitlendirmesi uygulandı.
- **Test:** 494 sentetik karede **%97,57** doğruluk.
- **Takip:** Tek fotoğraf her zaman yeterli değildir. Uygulama, son güvenilir konumdan üretilebilen yasal hamleleri görüntüden gelen tahminle karşılaştırır ve en tutarlı konumu seçer. Böylece tek karelik tanıma hataları oyun akışı içinde düzeltilir.

Gerçek taş takımlarıyla fark, bilinen en büyük eksikliktir. Bu nedenle tarayıcı demosuna **kare düzeltme** ve **JSON indirme** eklendi: kullanıcı yanlış okunan kareyi tıklayarak düzeltir, uygulama fotoğraf + FEN + öneri çiftini kaydeder. Bu dosyalar, tanıma modelini gerçek fotoğraflarla yeniden eğitmek için etiketli veri olarak kullanılacaktır.

## 5. DSA — Stockfish'i karta sığdırmak

### Neden damıtma?

Stockfish'i olduğu gibi karta koymak iki nedenle uygun değildi:

1. **Lisans:** Referans yarışma reposunun lisansı MIT olmak zorunda; Stockfish GPL-3.0. İkilinin paketlenmesi lisans çatışması doğurur (uyum denetimi bunu kontrol eder).
2. **Donanım:** Stockfish'in arama yapısı kartın NPU'sunda (TIDL) çalışmaz; hızlandırıcı boş kalırdı.

Bu yüzden Stockfish yalnızca **öğretmen** olarak kullanıldı; bilgisi, karta giden küçük bir ağa aktarıldı. Böylece çıkarım tek ileri geçişe indi, model 1,16 MB'a küçüldü ve NPU hedefi korundu.

### Veri ve etiketleme

- Bu proje için **4.000 rastgele oyun** üretildi; toplam **210.310 pozisyon** elde edildi.
- Etiketler **Stockfish 19**, `Threads=1`, **derinlik 10** ile üretildi. Windows'ta çok süreçli Stockfish kilitlendiği için etiketleme 8 paralel dilime ayrıldı; yaklaşık 10 dakikada tamamlandı, atlanan pozisyon olmadı.
- Bölme **oyun kimliğine** göre yapıldı: aynı oyunun hiçbir karesi birden fazla kümede yer almaz. Sonuç: **189.339 eğitim / 10.334 doğrulama / 10.637 test** pozisyonu.
- Dış veri seti veya hazır model kullanılmadı.

### Gösterim ve çıktılar

- **Girdi:** 18×8×8. On iki taş düzlemi, sıra düzlemi, dört rok hakkı düzlemi ve geçerken alma karesi.
- **Politika:** 64 `from` + 64 `to` + 5 terfi sınıfı. Hamle skoru bu üç logit'in toplamıdır; seçim **her zaman yasal hamleler** üzerinde yapılır (yasal maske). Böylece çıkış tensörü 4.096×4.096'lık bir hamle uzayı yerine 133 değerle temsil edilir.
- **Değer:** `tanh(clip(cp, ±1200) / 1200)`, **sıradaki oyuncunun** bakışından. Ölçek `dsa_meta.json` içinde tutulur ve çıkarımda okunur.

### Mimari ve eğitim

- 3 evrişim (32 → 64 → 64 kanal, 3×3, padding 1) + 256 gizli birim; **1.144.393 parametre**.
- PyTorch CPU, 14 tur, batch 512, cosine öğrenme hızı; tur başına yaklaşık 20 saniye. En iyi doğrulama checkpoint'i saklandı.
- Kodlama bir kez yapılıp bellekte `int8` tutulduğu için eğitim dakikalar mertebesinde kaldı.

### Nicemleme ve dışa aktarma

- ONNX sabit şekilli (`1×18×8×8`); ayrı derleme adımı yok. Model, `onnxruntime` + `TIDLExecutionProvider` ile yüklenmek üzere hazırlandı; kart üzerinde çalıştığı henüz **doğrulanmadı**.
- FP32 ONNX **4,58 MB** → statik QDQ **INT8** **1,16 MB**.
- PyTorch ile ONNX arasındaki en büyük fark **4,8×10⁻⁶**; nicemleme kaybı top-1'de **0,8 puan** (0,372 → 0,364).

## 6. Sonuçlar

`degerlendir.sh` ile `test-seti/` üzerinde üretilen `sonuc.json`:

| Ölçüm | Değer |
|---|---|
| Top-1 hamle uyumu (DSA, INT8) | **0,364** (182/500) |
| Top-1 hamle uyumu (FP32) | 0,372 |
| Rastgele seçim tabanı | 0,050 |
| Top-3 hamle uyumu | 0,598 |
| Değerlendirme MAE | 494 cp (sabit 0 tahmini: 619 cp) |
| Gecikme p50 / p95 | 0,27 / 0,31 ms |
| Tahta/sn (masaüstü CPU) | ≈ 3.650 |
| Model boyutu | 1,16 MB (FP32: 4,58 MB) |
| Taş tanıma doğruluğu | 0,9757 (482/494) |

**Yorum:** Ağ, yasal hamle sayısına göre rastgele seçimin yaklaşık **7 katı** isabet ediyor; Stockfish'in hamle tercihlerini gerçekten öğrenmiş durumda. Buna karşılık skor başlığı zayıf: ±1200 cp aralığında ortalama 494 cp hata, hiçbir şey öngörmeyen "0 cp" tahmininden yalnızca %20 iyi. Bu nedenle arayüzde puan göstergesi "yaklaşık" olarak sunulur; hamle önerisi politika başlığından gelir.

Ölçümler masaüstü CPU'da alınmıştır. Kart üzerindeki TIDL/CPU ölçümleri aynı `degerlendir.sh` komutuyla yenilenecek ve README tablosu kart değerleriyle güncellenecektir.

## 7. Mühendislik, doğrulama ve tekrarlanabilirlik

- **Yarışma çıktısı:** `degerlendir.sh`, `test-seti/pozisyonlar.jsonl` üzerinde modeli çalıştırıp `metrik_adi` ve `metrik_degeri` alanlarını içeren `sonuc.json` üretir.
- **Uyum denetimi:** `olcum/kontrol.py`; repoda Stockfish ikilisi yok, lisans MIT ile uyumlu, README şablon başlıkları korunuyor.
- **Test:** 49 birim testi ve 10/10 `selftest` geçiyor. `selftest` ayrıca DSA ONNX ağını ve yasal hamle maskesini uçtan uca kontrol eder.
- **Eğitim hattı:** `training/pozisyon_uret.py`, `etiketle.py`, `birlestir.py`, `distil.py`, `onnx_aktar.py`, `test_seti_olustur.py` — tümü betikle ve tekrar üretilebilir.
- **Tarayıcı demosu:** `training/tarayici_aktar.py` ağırlıkları JavaScript'e aktarır, `training/demo_birlestir.py` tek dosyaya paketler. Demo, aynı pozisyonda PyTorch/ONNX ile **aynı hamleyi** veriyor (İtalyan açılışında `d4`, ikinci test pozisyonunda `Nxe5`); tahta okuma ve köşe eşlemesi ayrıca doğrulandı.
- **Dokümantasyon:** README, `docs/mimari.svg`, `docs/duzenek.svg`, `docs/demo/README.md`, `training/README.md` ve `YAPILACAKLAR.md` Türkçe tutulur.

## 8. Sınırlar ve yol haritası

1. **Kart ölçümü:** T3 Gemstone O1 fiziksel olarak henüz yok. Kart geldiğinde `TIDLExecutionProvider` ile `degerlendir.sh` çalıştırılacak; gecikme ve FPS değerleri kart üzerinde yenilenecek.
2. **Gerçek taş verisi:** Takım liderinin geri bildirimi, modelin yalnızca aynı tür tahta ve taşlarla denendiği yönünde. 2–3 oyun fotoğrafı ve PGN toplanacak; farklı taş takımı ve iki farklı ışık koşulu (gün ışığı + lamba) ile tanıma modeli ince ayar edilecek. Tarayıcı demosunun JSON çıktısı bu veriyi etiketlemeyi kolaylaştırıyor.
3. **Değer başlığı:** Daha fazla pozisyon, değer kalibrasyonu ve daha güçlü öğretmen ile iyileştirilecek; arayüzde bu başlık "yaklaşık" olarak kalacak.
4. **Demo videosu:** 30–90 saniyelik, kesintisiz çekim (kart ve düzenek → kamera → tahta tanıma → DSA önerisi → `degerlendir.sh`) hazırlanıp README'ye bağlanacak.
5. **Teslim paketi:** Takım adı kesinleşince `takimlar/<takim-adi>/` klasörü oluşturulacak ve `olcum/kontrol.py` ile doğrulanacak.

## 9. Kazanımlar

Bu proje boyunca uçtan uca şu yetkinlikler uygulandı:

- **Uçta yapay zekâ:** model boyutu, gecikme ve bellek kısıtları altında tasarım; çıkarımın tamamının cihazda çalışması.
- **Bilgi damıtma:** güçlü bir öğretmenden (Stockfish) küçük bir öğrenci ağına politika ve değer aktarımı.
- **Model sıkıştırma:** ONNX dışa aktarma, statik QDQ INT8 nicemleme, nicemleme kaybının ölçülmesi.
- **Bilgisayarlı görü:** perspektif düzeltme, kare bölütleme, küçük CNN ile sınıflandırma, hatalı kare düzeltme.
- **Satranç alan bilgisi:** yasal hamle üretimi, çarpanlara ayrılmış politika, yasal maske, FEN ve SAN gösterimi.
- **Ölçüm ve doğrulama:** oyun bazında ayrık test kümesi, rastgele taban, tekrarlanabilir `sonuc.json`, birim testleri.
- **Etik ve lisans uyumu:** fair-play sınırının açıkça tanımlanması, GPL-3.0 araçların yalnızca eğitimde kullanılması, MIT uyumlu teslim.

## Kapanış

Satranç Koçu, bir yarışma prototipinden fazlası olarak; kamera, bilgisayarlı görü, satranç kuralları, damıtma, nicemleme ve uçta çıkarımı tek bir tekrarlanabilir hatta birleştiriyor. Eksikler açıkça ölçülmüş ve raporlanmıştır: kart ölçümü, gerçek taş verisi ve demo videosu tamamlandığında sistem teslim edilebilir duruma gelecektir.

Saygılarımla,

<div class="imza">
  <div class="imza-ad">GÖKTUĞ EFE ŞAHİN</div>
  <div class="imza-tarih">14 Aralık 2026</div>
</div>
