# Datathon Sunum Notlari

## 1. Proje Konusu

Bu proje, Pekin'deki 12 hava kalitesi izleme istasyonu icin 6 farkli kirleticinin gelecekteki degerlerini tahmin etmeyi amaclar.

Tahmin edilen kirleticiler:

- PM2.5
- PM10
- SO2
- NO2
- CO
- O3

Tahmin ufuklari:

- 3 saat
- 6 saat
- 12 saat
- 24 saat
- 48 saat

Toplamda 30 farkli hedef degisken tahmin edilmektedir.

## 2. Veri Seti ve Ozellikler

Veri setinde asagidaki tipte degiskenler kullanilmistir:

- Istasyon bilgisi
- Tarih ve saat bilgileri
- Haftanin gunu ve hafta sonu bilgisi
- Anlik kirletici degerleri
- Sicaklik, basinç, yagis, ruzgar hizi, ruzgar yonu gibi hava durumu degiskenleri
- Gecikmeli ozellikler
- Rolling ortalama ozellikleri

Bu ozellikler sayesinde model, hem zaman serisi davranisini hem de meteorolojik etkileri kullanabilir.

## 3. Kullanilan Yaklasim

Projede basit median tabanli yaklasim yerine daha guclu bir iki-asamali model kurulmustur.

Izlenen adimlar:

1. Veri yuklendi.
2. Zaman bilgisi kullanilarak egitim ve holdout ayrimi yapildi.
3. Kategorik degiskenler uygun bicimde kodlandi.
4. Eksik degerler guvenli sekilde ele alindi.
5. Her hedef degisken icin ayri bir Ridge modeli egitildi.
6. Ek olarak residual tabanli LightGBM modelleri kuruldu.
7. Hedef bazli agirliklarla Ridge ve LightGBM tahminleri blend edildi.
8. Tahminler sifirin altina dusmeyecek sekilde kirpildi.
9. Sonuclar resmi metrik mantigina uygun holdout skoruyla degerlendirildi.

## 4. Elde Edilen Sonuc

En guclu yerel ensemble modelin holdout sonucunda elde ettigi ana skor:

`holdout_normalized_equal_pollutant_mae = 0.477943`

Kirletici bazli skorlar:

- PM2.5: 0.532453
- PM10: 0.488712
- SO2: 0.489918
- NO2: 0.438452
- CO: 0.700470
- O3: 0.217651

Bu sonuc, onceki Ridge baseline'a, `advanced_blend.py` modeline ve basit median baseline'a gore belirgin bir iyilesme saglamistir.

## 5. Projenin Guclu Yanlari

- Hemen calisan, tekrar uretilebilir bir cozumdur.
- Yarismadaki resmi hedef yapiya uygundur.
- Zaman tabanli validasyon kullandigi icin daha gercekci performans olcumu verir.
- Hem lag hem rolling hem de hava durumu ozelliklerini birlikte kullanir.
- Lineer ve agac tabanli modellerin guclerini birlikte kullanir.
- Secili hedeflerde CatBoost override kullanarak en iyi modelin hedefe gore degismesine izin verir.

## 6. Gelistirme Fikirleri

Bir sonraki asamada su iyilestirmeler yapilabilir:

- Her kirletici icin ayri ozellik secimi
- Daha guclu agac tabanli modeller
- Istasyon bazli ozel modeller
- Farkli zaman bazli cross-validation senaryolari
- Blend veya ensemble yaklasimlari

## 7. Juriye Kisa Anlatim Metni

Bu projede, Pekin'deki 12 hava kalitesi istasyonu icin 6 farkli kirleticinin 3 saatten 48 saate kadar uzanan tahminlerini urettim. Veride anlik olcumler, hava durumu degiskenleri, gecikmeli ozellikler ve rolling ortalamalar bulunuyordu. Basit bir baseline yerine, zaman bazli holdout validasyonu kullanan coklu model ensemble yaklasimi kurdum. Once her hedef icin Ridge modeli egittim, sonra residual tabanli LightGBM modelleri ekleyip tahminleri hedef bazli blend ettim. Son asamada, fayda verdigi gozlenen secili hedeflerde CatBoost override kullanarak ensemble'i daha da guclendirdim. Sonuc olarak holdout skorunda 0.477943 degerine ulastim ve yuklemeye hazir daha guclu bir submission dosyasi urettim.

## 8. 5 Slaytlik Sunum Akisi

### Slayt 1 - Problem

- Hava kalitesi tahmini
- 12 istasyon
- 6 kirletici
- 5 zaman ufku

### Slayt 2 - Veri

- Zaman degiskenleri
- Hava durumu
- Gecikmeli degerler
- Rolling ortalamalar

### Slayt 3 - Yontem

- Zaman bazli holdout
- Feature preprocessing
- Ridge + LightGBM residual blend + secili CatBoost override
- Hedef bazli modelleme

### Slayt 4 - Sonuclar

- Holdout skor: 0.477943
- Kirletici bazli performans
- Baseline'a gore iyilesme

### Slayt 5 - Sonraki Adimlar

- Daha guclu modeller
- Ensemble
- Istasyon bazli optimizasyon
