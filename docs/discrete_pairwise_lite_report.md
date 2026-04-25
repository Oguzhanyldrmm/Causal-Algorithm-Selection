# Discrete Track Pairwise-Lite Experiment Report

Bu rapor, discrete veri setleri icin algoritma secim deneyinin baslangictan final learned modele kadar olan surecini tek yerde anlatir.

Bu dokumanin amaci su soruya net cevap vermektir:

> Bir discrete observational dataset geldiginde, hangi 3-4 causal discovery algoritmasini kisa listeye almalıyiz?

Bu deneyde hedef tek bir "kazanan" algoritmayi bulmak degildir. Hedef, gercekte iyi calisan algoritmalari ilk 3-4 aday icinde toplamaktir.

## 1. Kisa Ozet

- Track bazli gittik; bu rapor sadece `discrete` track'i kapsar.
- Final candidate pool:
  - `PC_discrete`
  - `FCI`
  - `HC`
  - `Tabu`
  - `K2`
- Ilk yaklasimimiz manual heuristic baseline idi.
- Sonra learned modeller denendi:
  - `Elastic Net regression`
  - `top3 classification`
  - `pairwise linear ranking`
  - `pairwise-lite ranking`
- Final learned aday olarak `pairwise_lite_ranking` secildi.
- Genisletilmis discrete evaluation havuzunda `pairwise_lite`, `manual` baseline'i ortalamada gecti:
  - exact eval `precision@3`: `0.7222` vs `0.5556`
  - exact eval `precision@4`: `0.8750` vs `0.7917`

Kisa sonuc:

- `manual` artik sadece baseline.
- `pairwise_lite` su an discrete track icin ana learned aday.
- Hala "tamamlandi" demiyoruz; ama su ana kadarki en iyi generalization sinyali bu modelden geldi.

## 2. Problem Tanimi

Baslangicta su soru soruldu:

> "Bir dataset geldigi zaman, bu dataset icin hangi algoritmalar daha uygun?"

Ilk denemelerde problem "winner prediction" gibi ele alindi:

- en iyi algoritma kim?
- top-1 dogru mu?

Sonra gorduk ki bu framing bizim asil amacimiza tam uymuyor. Cunku pratikte istedigimiz sey sunlar:

- tek bir algoritma secmek degil
- 3-4 algoritmalik guvenilir bir aday havuzu cikarmak

Bu nedenle objective su hale getirildi:

> "Gercekte iyi calisan algoritmalar, onerilen ilk 3-4 algoritma icinde mi?"

Bu da dogrudan retrieval problemi demektir.

## 3. Neyi Optimize Ettik?

### 3.1 Ana hedef

Ana hedef:

- `top-3 candidate retrieval`
- yardimci olarak `top-4 candidate retrieval`

Yani modelin basarisi su soruyla olculdu:

- Gercekte iyi algoritmalar, modelin verdigi `top-3` veya `top-4` liste icinde mi?

### 3.2 Neden top-k?

Cunku uygulamada kullaniciya tek algoritma vermek yerine sunu vermek daha mantikli:

- 1. aday
- 2. aday
- 3. aday
- gerekirse 4. yedek aday

Bu sayede:

- top-1 yanlis olsa bile sistem faydali kalir
- zayif algoritmalar ust siralara cikmamis olur

## 4. Ground Truth'tan "Gercek" Top-3 Nasıl Uretildi?

Her dataset icin once secili algoritmalar calistirildi. Sonra her algoritma ground truth graph ile karsilastirildi.

Kullanilan ana evaluator metrikleri:

- `SHD`
- `adjacency_f1`
- `directed_f1`
- `orientation_accuracy_on_recovered_edges`

Buradan uc ara skor turetildi:

### 4.1 Structural score

```text
normalized_inverse_shd = inverse_minmax(SHD)

structural_score =
    0.6 * normalized_inverse_shd
  + 0.4 * adjacency_f1
```

### 4.2 Directed score

```text
directed_score =
    0.7 * directed_f1
  + 0.3 * orientation_accuracy_on_recovered_edges
```

### 4.3 Combined score

```text
combined_score =
    0.7 * structural_score
  + 0.3 * directed_score
```

Bu demek oluyor ki:

- once graph'in yapisal kalitesi olculuyor
- sonra yon dogrulugu olculuyor
- en sonda ikisi tek bir skora indirgeniyor

### 4.4 Actual top-3 ve actual top-4 nasil tanimlandi?

Her dataset icin, secili 5 algoritma kendi icinde `combined_score`a gore siralandi.

Sonra:

- `actual_top3` = `combined_score`a gore ilk 3 algoritma
- `actual_top4` = `combined_score`a gore ilk 4 algoritma

Yani "gercekte iyi algoritmalar" ifadesi bu calismada `combined_score` ile tanimlandi.

Not:

- `combined_score` nihai mutlak gercek degil
- ama bu calisma icin en mantikli ara supervision label'i olarak kullanildi

## 5. Predicted Top-3 Nasil Uretildi?

Her model, her dataset icin her algoritmaya bir suitability skoru verir.

Sonra:

- `predicted_top3` = en yuksek 3 skorlu algoritma
- `predicted_top4` = en yuksek 4 skorlu algoritma

Bu predicted listeler `actual_top3` ve `actual_top4` ile karsilastirildi.

## 6. Kullanilan Basari Metrikleri

Ana KPI'lar:

- `precision@3`
- `recall@3`
- `precision@4`
- `recall@4`

Yardimci KPI'lar:

- `best_algorithm_in_top3`
- `best_algorithm_in_top4`
- `jaccard_top3`
- `jaccard_top4`
- `score_vs_combined_spearman`

Not:

- `actual_top3` her zaman 3 algoritmadan olustugu icin
  - `precision@3 = recall@3`
- `actual_top4` her zaman 4 algoritmadan olustugu icin
  - `precision@4 = recall@4`

Bu yuzden bu raporda bu ciftler sayisal olarak esit gorunur.

## 7. Neden Track Bazli Gittik?

Ana pipeline'da zaten eligibility filtresi var. Dataset tipi neyse sadece ona uygun algoritmalar yariyor.

Bu nedenle tek bir global formulu her veri tipine zorlamadik.

Bu raporun kapsami:

- sadece `discrete` track

`continuous` ve `mixed` track ayri ele alinacak.

## 8. Discrete Candidate Pool

Bu deney boyunca tum datasetlerde ayni candidate pool kullanildi:

| Algorithm | Family | Kisa Aciklama |
|---|---|---|
| `PC_discrete` | Constraint-based | Discrete independence test tabanli PC |
| `FCI` | Constraint-based | Latent confounding ihtimaline daha dayanikli kural tabanli yontem |
| `HC` | Score-based | Hill-climbing arama |
| `Tabu` | Score-based | Tabu search ile score-based arama |
| `K2` | Score-based | Greedy parent search / K2 |

Bu 5 algoritma secildi cunku:

- hepsi discrete track icin anlamli
- ortak benchmark havuzunda makul runtime ile kosulabiliyorlar
- adil bir "common subset" olusturuyorlar

## 9. Datasetler Nasil Kullanildi?

Bu rapordaki datasetler:

| Dataset | Source | Split | Truth Type | n_samples | n_features |
|---|---|---:|---|---:|---:|
| `alarm` | bnlearn | train | exact_bn_sem | 10000 | 37 |
| `barley` | bnlearn | train | exact_bn_sem | 4000 | 48 |
| `child` | bnlearn | train | exact_bn_sem | 5000 | 20 |
| `hailfinder` | bnlearn | train | exact_bn_sem | 5000 | 56 |
| `hepar2` | bnlearn | train | exact_bn_sem | 3000 | 70 |
| `insurance` | bnlearn | train | exact_bn_sem | 5000 | 27 |
| `mildew` | bnlearn | train | exact_bn_sem | 4000 | 35 |
| `water` | bnlearn | train | exact_bn_sem | 5000 | 32 |
| `win95pts` | bnlearn | train | exact_bn_sem | 3000 | 76 |
| `asia` | bnlearn | eval | exact_bn_sem | 5000 | 8 |
| `cancer` | bnlearn | eval | exact_bn_sem | 5000 | 5 |
| `earthquake` | bnlearn | eval | exact_bn_sem | 5000 | 5 |
| `survey` | bnlearn | eval | exact_bn_sem | 5000 | 6 |
| `cat_chain` | CSuite | eval | exact_bn_sem | 8000 | 3 |
| `cat_collider` | CSuite | eval | exact_bn_sem | 8000 | 3 |
| `sachs` | Sachs reference | external | real_reference | 10000 | 11 |

### 9.1 Split mantigi

#### Exact train

Bu 9 dataset learned modelin egitim havuzudur:

- `alarm`
- `barley`
- `child`
- `hailfinder`
- `hepar2`
- `insurance`
- `mildew`
- `water`
- `win95pts`

#### Exact eval

Bu 6 dataset train'de kullanilmadi. Bunlar discrete track icin gercek holdout evaluation setidir:

- `asia`
- `cancer`
- `earthquake`
- `survey`
- `cat_chain`
- `cat_collider`

#### External eval

- `sachs`

Bu dataset exact BN benchmark gibi degil, `real_reference` sinifinda tutuldu.

## 10. Train / Eval Protokolu

### 10.1 Exact train metriği nasil hesaplandi?

`exact_train` sayilari aslinda train setinde "kendine bakma" sonucu degildir.

Burada `leave-one-dataset-out` (LODO) kullanildi:

1. Train setindeki datasetlerden biri disarida tutulur.
2. Kalan train datasetlerle model fit edilir.
3. Disarida tutulan datasette tahmin yapilir.
4. Bu islem tum train datasetler icin tekrarlanir.
5. Ortalama train metriği boyle hesaplanir.

Bu iyi bir sey cunku train metrikleri bile gercek anlamda holdout metriklerdir.

### 10.2 Exact eval nasil hesaplandi?

Son model, tum exact train datasetleri ile tekrar fit edildi.
Ardindan hic kullanilmamis exact eval datasetlerinde test edildi.

### 10.3 External eval nasil hesaplandi?

Ayni final model, `sachs` datasetinde test edildi.

## 11. Ilk Baseline: Manual Heuristic

Ilk sistem manuel bir suitability formulu idi.

Formul:

```text
manual_score(algorithm, dataset) =
    bias_algorithm
  + sum(weight_algorithm,feature * normalized_feature_value)
```

Bu profilin adi:

- `v3_1_combined`

Buradaki fikir suydu:

- her algoritma icin elle bir bias ver
- dataset ve proxy-graph feature'larina da agirlik ver

Manual skor yuksekse, algoritmanin bu dataset icin daha uygun oldugu varsayildi.

## 12. Neden Regression Yetmedi?

`combined_score` regression tabanli `Elastic Net` denendi.

Ama iki temel problem goruldu:

1. Regression objective, retrieval objective ile tam uyumlu degildi.
2. Model cogunlukla feature ogrenmek yerine bias ogreniyordu.

Yani model su soruyu iyi cevaplamiyordu:

- "Bu datasette hangi algoritmalar ilk 3'e girmeli?"

Bu nedenle ranking tabanli yaklasima gecildi.

## 13. Pairwise Ranking Nedir?

Pairwise ranking su soruyu ogrenir:

> "Ayni dataset icinde algoritma A, algoritma B'den daha iyi mi?"

Bu, bizim probleme regression'dan daha dogal oturur. Cunku bizim sorunumuz mutlak skor tahmini degil, siralama problemidir.

## 14. Final Learned Model: Pairwise-Lite

### 14.1 Neden "lite"?

Tam pairwise model guclu olsa da daha fazla feature kullaniyordu.
Veri az oldugu icin daha sade bir model tercih edildi.

`pairwise-lite` su prensiple kuruldu:

- az sayida feature
- daha guclu regularization
- dusuk varyans
- daha general davranis

### 14.2 Pairwise-lite formulu

Her algoritma icin bir skor tanimlanir:

```text
score(a, d) =
    bias_a
  + w_a1 * x1(d)
  + w_a2 * x2(d)
  + ...
```

Burada:

- `a` = algoritma
- `d` = dataset
- `x_i(d)` = datasetten cikarilan normalize feature

Sonra pairwise tercih su sekilde yorumlanir:

```text
P(a beats b | d) = sigmoid(score(a, d) - score(b, d))
```

Pratikte final siralama icin her algoritmanin `score(a, d)` degeri hesaplanir ve buyukten kucuge siralanir.

### 14.3 Kullanilan feature'lar

Final pairwise-lite model sadece 5 feature kullandi:

| Feature | Anlamı |
|---|---|
| `sample_to_feature_ratio` | `n_samples / n_features` |
| `max_abs_correlation` | veri icindeki en guclu bagimlilik sinyali |
| `avg_clustering_coefficient` | proxy graph'in ne kadar clusterli oldugu |
| `num_connected_components` | proxy graph'in kac bagli parcaya ayrildigi |
| `modularity` | topluluk yapisinin ne kadar belirgin oldugu |

Tum bu feature'lar modele girmeden once normalize edildi.

### 14.4 Hiperparametreler

Final `pairwise-lite` ayarlari:

- model: `LogisticRegression`
- objective: pairwise binary preference learning
- penalty: `L2`
- solver: `liblinear`
- `fit_intercept = False`
- `max_iter = 20000`
- `C = 0.25`

`C = 0.25` secimi daha guclu regularization demektir.

### 14.5 Final katsayilar

Asagidaki tablo final `pairwise_lite_ranking` katsayilaridir.

| Algorithm | Bias | sample_to_feature_ratio | max_abs_correlation | avg_clustering_coefficient | num_connected_components | modularity |
|---|---:|---:|---:|---:|---:|---:|
| `PC_discrete` | `0.2645` | `0.0650` | `0.7757` | `0.5758` | `-0.3956` | `0.0193` |
| `FCI` | `0.0684` | `0.1877` | `0.3829` | `0.6763` | `-0.6802` | `-0.2701` |
| `HC` | `0.1300` | `0.0585` | `-0.3703` | `-0.5356` | `0.6104` | `-0.0367` |
| `Tabu` | `-0.1877` | `-0.1037` | `-0.6300` | `-0.6403` | `0.4303` | `-0.1818` |
| `K2` | `-0.2751` | `-0.2075` | `-0.1583` | `-0.0762` | `0.0350` | `0.4693` |

### 14.6 Katsayilar nasil okunur?

Ornek yorumlar:

- `PC_discrete` ve `FCI`, yuksek `max_abs_correlation` ve yuksek `avg_clustering_coefficient` rejimlerinde gucleniyor.
- `HC` ve `Tabu`, yuksek `num_connected_components` tarafinda goreli avantaj aliyor.
- `K2`, digerlerine gore `modularity`den daha cok fayda goruyor.

Bu guzel bir isaret cunku model sadece type-bias degil, yapisal sinyaller de ogreniyor.

## 15. Manual Baseline ile Pairwise-Lite Arasindaki Fark

### Manual

- insan eliyle yazildi
- domain sezgisi + weight tuning ile geldi
- aciklanabilir
- ama gercek anlamda learned degil

### Pairwise-lite

- veriden ogrenildi
- retrieval objective ile daha uyumlu
- daha sade
- discrete holdout eval'de manual'i ortalamada gecti

## 16. Aggregate Sonuclar

Asagidaki tablo en onemli karsilastirmadir: `manual` vs `pairwise_lite`.

| Split | Method | P@3 | R@3 | P@4 | R@4 | Score vs Combined Spearman |
|---|---|---:|---:|---:|---:|---:|
| exact train (LODO) | manual | `0.7037` | `0.7037` | `0.7500` | `0.7500` | `0.1938` |
| exact train (LODO) | pairwise_lite | `0.6667` | `0.6667` | `0.8333` | `0.8333` | `0.3990` |
| exact eval | manual | `0.5556` | `0.5556` | `0.7917` | `0.7917` | `-0.0435` |
| exact eval | pairwise_lite | `0.7222` | `0.7222` | `0.8750` | `0.8750` | `0.3175` |
| external (`sachs`) | manual | `0.6667` | `0.6667` | `0.7500` | `0.7500` | `0.1539` |
| external (`sachs`) | pairwise_lite | `0.6667` | `0.6667` | `1.0000` | `1.0000` | `0.2052` |

### Bu tablo nasil okunmali?

- Train LODO tarafinda manual top-3'te biraz daha iyi.
- Ama pairwise-lite top-4'te daha iyi.
- Asil onemli kisim exact eval:
  - pairwise-lite hem top-3 hem top-4'te manual'i geciyor.
- External `sachs`ta top-3 esit, top-4 pairwise-lite daha iyi.

Bu nedenle learned model icin en guclu arguman su:

> Holdout discrete eval datasetlerinde pairwise-lite, manual baseline'dan daha iyi ortalama retrieval veriyor.

## 17. Dataset Bazli Evaluation Sonuclari

Asagidaki tablo sadece `evaluation` ve `external` datasetleri icin verilmistir. Cunku final karar burada verilir.

| Dataset | Split | Actual Top-3 | Manual Pred Top-3 | Pairwise-Lite Pred Top-3 | Manual P@3 | Lite P@3 | Manual P@4 | Lite P@4 |
|---|---|---|---|---|---:|---:|---:|---:|
| `asia` | exact_eval | `K2, HC, Tabu` | `Tabu, HC, PC_discrete` | `PC_discrete, FCI, HC` | `0.6667` | `0.3333` | `1.0000` | `0.7500` |
| `cancer` | exact_eval | `HC, Tabu, K2` | `Tabu, HC, K2` | `HC, Tabu, PC_discrete` | `1.0000` | `0.6667` | `0.7500` | `1.0000` |
| `cat_chain` | exact_eval | `HC, Tabu, FCI` | `PC_discrete, FCI, K2` | `PC_discrete, FCI, HC` | `0.3333` | `0.6667` | `0.7500` | `1.0000` |
| `cat_collider` | exact_eval | `PC_discrete, FCI, HC` | `Tabu, HC, K2` | `PC_discrete, HC, FCI` | `0.3333` | `1.0000` | `0.7500` | `0.7500` |
| `earthquake` | exact_eval | `K2, PC_discrete, FCI` | `Tabu, HC, K2` | `PC_discrete, HC, FCI` | `0.3333` | `0.6667` | `0.7500` | `0.7500` |
| `survey` | exact_eval | `HC, Tabu, PC_discrete` | `Tabu, HC, K2` | `HC, Tabu, PC_discrete` | `0.6667` | `1.0000` | `0.7500` | `1.0000` |
| `sachs` | external_eval | `FCI, HC, Tabu` | `Tabu, HC, K2` | `HC, PC_discrete, Tabu` | `0.6667` | `0.6667` | `0.7500` | `1.0000` |

## 18. Sonuclarin Yorumu

### Pairwise-lite'in guclu oldugu yerler

- `cat_chain`
- `cat_collider`
- `earthquake`
- `survey`
- external `sachs` top-4

### Manual'in daha iyi kaldigi yerler

- `asia`
- `cancer` top-3

### En onemli gozlem

Pairwise-lite, evaluation havuzu buyudukce dusmek yerine ortalamada guclendi.
Bu bizim icin en kritik sinyal.

Yani model sadece train benchmarklarini ezberliyor gibi durmuyor.

## 19. Neden Bu Sonucu Onemli Goruyoruz?

Cunku bu deneyde hedef suydu:

- manual baseline'i tamamen atmadan
- ama sonunda tek basina calisabilecek learned bir modele gecmek

Su anda ilk kez su cumleyi teknik olarak savunabiliyoruz:

> Discrete track icin pairwise-lite, manual baseline'dan daha guclu bir learned aday haline geldi.

Bu "tamam artik urune koyduk" demek degil.
Ama "artik ana learned adayimiz bu" demek icin yeterli.

## 20. Bu Model Hakkinda Dürüst Notlar

Bu model hala kusursuz degil.

Acik sinirlar:

- `asia` gibi kucuk benchmarklarda zayif
- bazi datasetlerde K2'yi hala yeterince yukari cekemiyor
- `pathfinder_discrete` gibi daha agir discrete benchmarklarda henuz tam stress-test yapilmadi

Bu yuzden raporun dogru final cumlesi su:

> Pairwise-lite su anda discrete track icin en iyi learned candidate modeldir; ancak daha fazla medium-size exact discrete evaluation ile dogrulanmasi gerekir.

## 21. Son Karar

Bu raporun sonunda benim net onerim:

- urun mantiginda `manual` sadece baseline/reference olarak kalsin
- discrete learned model adayi olarak `pairwise_lite_ranking` ilerletilsin
- yeni discrete evaluation datasetleri geldikce ana karsilastirma:
  - `manual`
  - `pairwise_lite`

olsun.

## Appendix A - Final Pairwise-Lite Coefficients

```json
{
  "bias__PC_discrete": 0.2644658689229722,
  "bias__FCI": 0.06836859905671645,
  "bias__HC": 0.12996899538806483,
  "bias__Tabu": -0.18773861749778226,
  "bias__K2": -0.275064845869971,
  "PC_discrete__sample_to_feature_ratio": 0.06502970385301052,
  "PC_discrete__max_abs_correlation": 0.7757360183515621,
  "PC_discrete__avg_clustering_coefficient": 0.5757900428268656,
  "PC_discrete__num_connected_components": -0.39555954140793637,
  "PC_discrete__modularity": 0.01928970732865205,
  "FCI__sample_to_feature_ratio": 0.18770939293969033,
  "FCI__max_abs_correlation": 0.38288016489831306,
  "FCI__avg_clustering_coefficient": 0.6763076619833838,
  "FCI__num_connected_components": -0.6801994210186344,
  "FCI__modularity": -0.27006784263768635,
  "HC__sample_to_feature_ratio": 0.0585472234671463,
  "HC__max_abs_correlation": -0.37029489420175477,
  "HC__avg_clustering_coefficient": -0.5355784017259726,
  "HC__num_connected_components": 0.6104409835806752,
  "HC__modularity": -0.03668728723599963,
  "Tabu__sample_to_feature_ratio": -0.10374217428723015,
  "Tabu__max_abs_correlation": -0.629987021030999,
  "Tabu__avg_clustering_coefficient": -0.6403363721740947,
  "Tabu__num_connected_components": 0.43031580587494955,
  "Tabu__modularity": -0.18180690246414977,
  "K2__sample_to_feature_ratio": -0.20754414597261708,
  "K2__max_abs_correlation": -0.15833426801712153,
  "K2__avg_clustering_coefficient": -0.0761829309101821,
  "K2__num_connected_components": 0.03500217297094589,
  "K2__modularity": 0.46927232500918364
}
```

## Appendix B - Manual Baseline (`v3_1_combined`) Weights Used in the Final Discrete Comparison

```json
{
  "PC_discrete": {
    "bias": 0.02,
    "weights": {
      "n_samples": 0.1,
      "n_features": -0.03,
      "continuous_ratio": -0.04,
      "categorical_ratio": 0.1,
      "mean_abs_correlation": 0.04,
      "max_abs_correlation": 0.05,
      "graph_density": 0.24,
      "avg_degree": 0.1,
      "degree_gini": -0.1,
      "avg_clustering_coefficient": 0.22,
      "graph_diameter": 0.03,
      "avg_shortest_path_length": 0.01,
      "modularity": 0.18,
      "num_connected_components": -0.1,
      "community_size_entropy": -0.05,
      "mean_betweenness_centrality": -0.03,
      "max_betweenness_centrality": -0.03
    }
  },
  "FCI": {
    "bias": 0.01,
    "weights": {
      "n_samples": 0.08,
      "n_features": -0.04,
      "continuous_ratio": 0.02,
      "categorical_ratio": 0.04,
      "mean_abs_correlation": 0.05,
      "max_abs_correlation": 0.06,
      "graph_density": 0.14,
      "avg_degree": 0.04,
      "degree_gini": -0.03,
      "avg_clustering_coefficient": 0.14,
      "graph_diameter": 0.01,
      "avg_shortest_path_length": 0.01,
      "modularity": 0.12,
      "num_connected_components": -0.04,
      "community_size_entropy": -0.02,
      "mean_betweenness_centrality": 0.04,
      "max_betweenness_centrality": 0.03
    }
  },
  "HC": {
    "bias": 0.0,
    "weights": {
      "n_samples": 0.05,
      "n_features": -0.06,
      "categorical_ratio": 0.02,
      "mean_abs_correlation": 0.05,
      "max_abs_correlation": 0.06,
      "graph_density": -0.04,
      "avg_degree": -0.02,
      "degree_gini": 0.1,
      "avg_clustering_coefficient": -0.03,
      "graph_diameter": -0.01,
      "avg_shortest_path_length": -0.01,
      "modularity": 0.0,
      "num_connected_components": 0.12,
      "community_size_entropy": 0.07,
      "mean_betweenness_centrality": 0.03,
      "max_betweenness_centrality": 0.03
    }
  },
  "Tabu": {
    "bias": 0.0,
    "weights": {
      "n_samples": 0.05,
      "n_features": -0.06,
      "categorical_ratio": 0.02,
      "mean_abs_correlation": 0.06,
      "max_abs_correlation": 0.07,
      "graph_density": -0.04,
      "avg_degree": -0.02,
      "degree_gini": 0.1,
      "avg_clustering_coefficient": -0.03,
      "graph_diameter": -0.01,
      "avg_shortest_path_length": -0.01,
      "modularity": 0.0,
      "num_connected_components": 0.12,
      "community_size_entropy": 0.07,
      "mean_betweenness_centrality": 0.04,
      "max_betweenness_centrality": 0.03
    }
  },
  "K2": {
    "bias": 0.0,
    "weights": {
      "n_samples": 0.07,
      "n_features": -0.05,
      "continuous_ratio": -0.02,
      "categorical_ratio": 0.04,
      "mean_abs_correlation": 0.08,
      "max_abs_correlation": 0.1,
      "graph_density": 0.04,
      "avg_degree": 0.02,
      "degree_gini": 0.04,
      "avg_clustering_coefficient": 0.04,
      "modularity": 0.04,
      "num_connected_components": 0.01,
      "community_size_entropy": 0.01,
      "feature_sparsity_ratio": 0.02
    }
  }
}
```

## Appendix C - Bu Raporun Dayandigi Ana Output

- Final retrieval comparison:
  - `output/heuristic_calibration/discrete_retrieval_v4/20260422T130251Z`
- Final pairwise-lite coefficients:
  - `output/heuristic_calibration/discrete_retrieval_v4/20260422T130251Z/pairwise_lite_model.json`
- Dataset bazli metrikler:
  - `output/heuristic_calibration/discrete_retrieval_v4/20260422T130251Z/dataset_level_metrics.csv`
