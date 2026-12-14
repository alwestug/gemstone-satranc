# Tarayıcı demosu

Kamera ya da fotoğraftan tahtayı okuyup hamle öneren, **kurulum gerektirmeyen** tek sayfalık uygulama.

- `index.html` — uygulama (ağırlıkları `agirliklar.js` dosyasından yükler).
- `agirliklar.js` — taş tanıma ağı + DSA ağırlıkları (base64 Float32, ~6 MB).
- `satranc-kocu-demo.html` — `training/demo_birlestir.py` ile üretilen **tek dosyalık** sürüm; ağırlıklar içine gömülüdür, e-postayla gönderilebilir (repoda tutulmaz).

## Nasıl çalışır

1. Sayfayı açın (`index.html` ya da tek dosya).
2. **Kamerayı başlat** deyin (tarayıcı izin ister) ya da **Fotoğraf yükle** ile bir tahta fotoğrafı seçin.
3. **Tahtayı işaretle** → tahtanın dört köşesine sırayla tıklayın:
   sol üst → sağ üst → sağ alt → sol alt. Fotoğraf beyaz tarafından çekildiyse
   sol üst köşe **a8**'dir; siyah tarafından çekildiyse **Sıra** düğmesiyle yönü çevirin.
4. **Tahtayı oku**: 64 kare taş tanıma ağından geçer, yasal hamleler üretilir,
   DSA tek ileri geçişte en iyi hamleyi ve yaklaşık değerlendirmeyi verir.
   Öneri, fotoğrafın üzerine okla çizilir.
5. Yanlış okunan kareyi **tıklayarak** düzeltebilirsiniz (boş → beyaz piyon → … → siyah şah).
6. **JSON indir** ile `{fotoğraf, FEN, öneri}` çiftini kaydedin. Bu dosya,
   gerçek taş fotoğraflarından etiketli veri toplamak için kullanılır.

Kamera izni verilmeyen tarayıcılarda (ör. dosyayı doğrudan açınca) fotoğraf yükleme
yolu her zaman çalışır.

## Sınırlar

- Taş tanıma ağı **sentetik** karelerle eğitildi; farklı taş takımlarında ve
  zor ışıkta yanılabilir. Bu yüzden kare düzeltme ve JSON kaydı vardır.
- Tarayıcıdaki DSA **FP32** ağırlıkları kullanır; karttaki INT8 ONNX ile küçük
  farklar olabilir.
- DSA, Stockfish'in yerini tutmaz: 500 pozisyonluk testte top-1 hamle uyumu
  %36,4 (rastgele taban %5,0). Arayüzde değerlendirme "yaklaşık" olarak sunulur.
- Tahta köşeleri elle işaretlenir; otomatik köşe bulma yalnızca Python
  uygulamasında vardır.

## Yeniden üretme

```bash
python training/tarayici_aktar.py     # ağırlıklar → docs/demo/agirliklar.js
python training/demo_birlestir.py     # tek dosya → docs/demo/satranc-kocu-demo.html
```

`tarayici_aktar.py`, `model/dsa.pt` dosyasını okur (repoda tutulmaz; eğitim
çıktısıdır). `agirliklar.js` repoda hazır durduğu için sayfa doğrudan açılabilir.
