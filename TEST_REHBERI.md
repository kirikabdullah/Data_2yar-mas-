# Proje Test Rehberi

## Proje su an bitti mi?

Evet, proje su an "gelismis teslim seviyesinde" calisiyor.

Bu ne demek:

- Gelismis model egitiliyor
- Gecerli submission dosyasi uretiliyor
- Holdout skoru hesaplaniyor
- Yarismaya yuklenebilir cikti hazir

Su anki en guclu teslim script'i `elite_ensemble.py` dosyasidir.

## Projenin nasil calistigini gormek icin ne yapmaliyim?

### 1. Script'i tekrar calistir

VS Code terminalinde:

```powershell
python elite_ensemble.py --output elite_submission.csv
```

Beklenen cikti:

```text
holdout_normalized_equal_pollutant_mae=0.477943
wrote_submission=elite_submission.csv
```

### 2. Kodun akisini incele

Bakman gereken dosya:

- `elite_ensemble.py`

Kod icinde sunlar olur:

1. Veri okunur.
2. Train ve test ayrilir.
3. Holdout validasyon yapilir.
4. Ozellikler duzenlenir.
5. Her hedef icin Ridge modeli egitilir.
6. Residual tabanli LightGBM modelleri egitilir.
7. Tahminler blend edilir.
8. Secili hedeflerde CatBoost override uygulanir.
9. Test verisi icin tahmin uretilir.
10. Submission CSV yazilir.

### 3. Uretilen sonucu ac

Bakman gereken dosya:

- `elite_submission.csv`

Burada her satir icin:

- `row_id`
- 30 adet tahmin kolonu

bulunur.

## Projenin ne kadar iyi calistigini nasil test ederim?

## Test 1 - Holdout skorunu kontrol et

Asil ilk test bu:

```powershell
python elite_ensemble.py --output elite_submission.csv
```

Buradaki `holdout_normalized_equal_pollutant_mae` ne kadar dusukse o kadar iyidir.

Su anki referans sonuc:

- `0.477943`

## Test 2 - Submission dosyasi olusuyor mu?

Sunu kontrol et:

- `elite_submission.csv` olusmus mu
- Dosya bos mu degil mi
- Kolonlar dogru mu

Ilk satiri kontrol etmek icin:

```powershell
Get-Content elite_submission.csv -TotalCount 3
```

## Test 3 - Negatif tahmin var mi?

Tahminlerin negatif olmamasi gerekiyor. Kontrol icin:

```powershell
@'
import pandas as pd
df = pd.read_csv("elite_submission.csv")
target_cols = [c for c in df.columns if c != "row_id"]
print((df[target_cols] < 0).sum().sum())
'@ | python -
```

Beklenen sonuc:

```text
0
```

## Test 4 - Kolonlar tam mi?

Submission formatinin dogru oldugunu kontrol etmek icin:

```powershell
@'
import pandas as pd
df = pd.read_csv("elite_submission.csv")
print(df.shape)
print(df.columns.tolist())
'@ | python -
```

Beklenen mantik:

- 31 kolon olmali
- 1 tane `row_id`
- 30 tane hedef kolonu

## Test 5 - Baseline karsilastirmasi yap

Basit baselina karsi kendi modelini gormek icin:

```powershell
python starter_baseline.py --output starter_submission.csv
python ridge_baseline.py --output ridge_submission.csv
python advanced_blend.py --output advanced_submission.csv
python elite_ensemble.py --output elite_submission.csv
```

`elite_ensemble.py` modelinin holdout metriği en iyi olmalidir.

## Test 6 - Yarismaya yukleyerek gercek puani gormek

Gercek performansi gormenin son adimi:

1. `elite_submission.csv` dosyasini yarismaya yukle
2. Leaderboard skorunu kontrol et
3. Bunu holdout skoruyla karsilastir

Bu en gercek sonuc olur, cunku private/public leaderboard asil test seti uzerinden hesaplanir.

## Su an senin icin minimum yapman gerekenler

1. `elite_submission.csv` dosyasini kaybetme.
2. Yarismaya yukle.
3. `SUNUM_NOTLARI.md` dosyasindan sunum metnini kullan.
4. Zaman kalirsa leaderboard sonucuna gore ikinci tur iyilestirme yap.
