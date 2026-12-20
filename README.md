# Data Science Portfolio

## ポートフォリオ概要

本ポートフォリオは、前職の日揮パラレルテクノロジーズ株式会社の採用インターンシップにおいて取り組んだ、2つのデータサイエンス課題の成果物です。

いずれも実社会の課題を想定したケーススタディであり、データの収集・前処理から探索的データ分析（EDA）、機械学習モデルの構築・評価、分析結果に基づく施策提案まで、一連のデータサイエンス業務に取り組みました。

**100時間以内に2つの課題の分析、モデル構築、評価、施策提案および報告資料の作成を行いました。**

なお、分析レポートは今回の転職活動に向けて再構成したものであり、Jupyter Notebookは分析当時のものを掲載しています。
<table>
  <tr>
    <th width="50%">Task 1: Object Detection</th>
    <th width="50%">Task 2: Time Series Analysis</th>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="./figures/object_detection.jpg" width="100%" alt="YOLOv8による車両検出結果">
    </td>
    <td align="center" width="50%">
      <img src="./figures/time_series_analysis.png" width="100%" alt="LightGBMによる人口流出数の予測結果">
    </td>
  </tr>
  <tr>
    <td align="center">
      YOLOv8による車両検出・交通量分析
    </td>
    <td align="center">
      LightGBMによる人口流出数の予測・要因分析
    </td>
  </tr>
  <tr>
    <td align="center">
      <b>YOLOv8</b>
    </td>
    <td align="center">
      <b>LightGBM × SHAP</b>
    </td>
  </tr>
  <tr>
    <td align="center">
      <a href="./task1/task1_object_detection_report.pdf">Report (PDF)</a>
      |
      <a href="./task1/notebook/">Source Code</a>
    </td>
    <td align="center">
      <a href="./task2/task2_time_series_analysis_report.pdf">Report (PDF)</a>
      |
      <a href="./task2/notebook/">Source Code</a>
    </td>
  </tr>
</table>

## プロジェクト一覧

| プロジェクト | 分析テーマ | 主な使用技術 |
|---|---|---|
| Task 1: Object Detection | 渋谷スクランブル交差点の車両検出・交通量分析 | YOLOv8、PyTorch、pandas |
| Task 2: Time Series Analysis | 広島県の人口流出要因分析・施策提案 | LightGBM、Random Forest、SHAP |

### 分析レポート

- [Task 1：物体検出レポート（PDF）](./task1/task1_object_detection_report.pdf)
- [Task 2：時系列分析レポート（PDF）](./task2/task2_time_series_analysis_report.pdf)

### ソースコード

- [Task 1：Object Detection Notebook](./task1/notebook/)
- [Task 2：Time Series Analysis Notebook](./task2/notebook/)

## 使用技術

| 分類 | 使用技術 |
|---|---|
| プログラミング言語 | Python |
| データ処理 | NumPy、pandas |
| データ可視化 | Matplotlib、Seaborn |
| 機械学習 | scikit-learn、LightGBM |
| 深層学習・物体検出 | PyTorch、Ultralytics、YOLOv8 |
| モデル解釈 | SHAP |
| 開発環境 | Jupyter Notebook、Python 3.10 |
| バージョン管理 | Git、GitHub |

## リポジトリのディレクトリ構成

```text
PORTFOLIO/
├── README.md
├── .gitignore
├── figures/
│   ├── object_detection.jpg
│   └── time_series_analysis.png
├── task1/
│   ├── task1_object_detection_report.pdf
│   └── notebook/
│       ├── 01_pretreated.ipynb
│       ├── 02_drawing_bbox_images.ipynb
│       ├── 03_modeling.ipynb
│       ├── 04_inference_testdata.ipynb
│       ├── 05_inference_alldata.ipynb
│       ├── 06_make_csv.ipynb
│       └── 07_count_eda.ipynb
└── task2/
    ├── task2_time_series_analysis_report.pdf
    └── notebook/
        ├── 01_make_dataframe_2022_v3.ipynb
        ├── 02_make_dataframe_2023_v3.ipynb
        ├── 03_make_dataframe_2023_v2.ipynb
        ├── 04_make_dataframe_2022_v2.ipynb
        ├── 05_eda_v3.ipynb
        ├── 06_modeling_v3.ipynb
        ├── 07_make_lag.ipynb
        ├── 08_modeling_lgb_v3.ipynb
        ├── 09_eda_v4.ipynb
        ├── 10_modeling_v4.ipynb
        ├── 11_make_lag_v4.ipynb
        ├── 12_modeling_lgb_v4.ipynb
        ├── 13_consideration.ipynb
        └── 14_consideration2.ipynb
```

| ディレクトリ・ファイル | 内容 |
|---|---|
| `README.md` | ポートフォリオの概要・分析内容・環境構築手順 |
| `.gitignore` | Gitの管理対象外とするファイルの設定 |
| `figures/` | 物体検出結果・時系列分析結果の画像 |
| `task1/` | 物体検出・交通量分析の成果物 |
| `task1/task1_object_detection_report.pdf` | 物体検出・交通量分析のレポート |
| `task1/notebook/` | 物体検出・交通量分析のNotebook |
| `task2/` | 時系列分析・人口流出要因分析の成果物 |
| `task2/task2_time_series_analysis_report.pdf` | 時系列分析・人口流出要因分析のレポート |
| `task2/notebook/` | 時系列分析・人口流出要因分析のNotebook |

---

## Task 1: Object Detection

### 課題名

渋谷スクランブル交差点を通過する車両を数えよ

### 課題の背景

文化の発信地である渋谷では、多種多様な車両を見かけることができます。

本課題では、データサイエンティストとして車両の種類を定義し、画像内の車両を種類ごとに検出・カウントする物体検出モデルを構築します。

さらに、検出結果を用いて時間帯別の交通状況を分析し、交通混雑の緩和や交通安全対策に向けた施策を検討します。

### 課題の目的

- 車両検出モデルの構築
- 車両の種類別・時間帯別の台数集計
- 平日と休日の交通状況の比較
- 分析結果に基づく交通施策の提案

### 検出対象

| クラス名 | 車両の種類 |
|---|---|
| car | 一般車両 |
| taxi | タクシー |
| truck | トラック |
| bus | バス |
| bike | 二輪車 |
| emergency | 緊急車両 |

### 分析の流れ

1. 画像データの選定・アノテーション
2. 訓練データ・検証データの作成
3. YOLOv8のファインチューニング
4. モデルの性能評価
5. 追加ファインチューニングによるモデルの改善
6. 全画像データに対する推論
7. 車両検出結果の集計・可視化
8. 交通状況の分析・施策提案

### モデルの評価結果

| 評価指標 | 試行1 | 試行2 | 試行3 |
|---|---:|---:|---:|
| mAP@0.5 | 0.852 | 0.872 | **0.884** |
| 最大F1-score | 0.82 | **0.84** | **0.84** |
| Confidence Threshold（最大F1時） | 0.539 | 0.115 | 0.499 |  

3回の学習を通じて、mAP@0.5は0.852から0.884へと
3.2ポイント改善しました。

試行3では、全試行の中で最も高いmAP@0.5（0.884）を達成し、
最大F1-scoreも0.84を維持しました。

一方、二輪車（bike）の検出性能は他のクラスと比較して低く、
訓練データの追加やデータ拡張を今後の改善策として検討しました。

### 物体検出結果

<p align="center">
  <img src="./figures/object_detection.jpg" width="90%" alt="YOLOv8による車両検出結果">
</p>

<p align="center">
  <em>Object Detection Results Using YOLOv8</em>
</p>

昼間・夜間の画像に対して、車両の種類、バウンディングボックスおよび信頼度を出力しています。

### 主な分析結果

- 車両の種類によって交通量の時間帯別傾向が異なることを確認
- 夜間にタクシーの検出台数が増加する傾向を確認
- 平日と休日の車両数の推移を比較
- 車両の種類別・時間帯別の交通状況を可視化

なお、本分析は1分間隔の静止画像における車両検出数を集計したものであり、交差点を通過した個々の車両を追跡して計測したものではありません。

### 施策提案

- 公共交通機関の利用促進による交通混雑の緩和
- 緊急車両の通行を考慮した交通安全対策

### モデルの改善案

- 二輪車の訓練データの追加
- データ拡張による検出精度の改善

詳細は[物体検出レポート（PDF）](./task1/task1_object_detection_report.pdf)を参照してください。

### 使用データ

| 項目 | 内容 |
|---|---|
| データ形式 | 画像データ |
| データ数 | 2,880枚 |
| 撮影間隔 | 1分 |
| 1日あたりの画像数 | 1,440枚 |
| 対象期間 | 平日・休日の計2日間 |
| 配布ファイル | FY25Spring_Quest_AI_Data.zip |

データの出典：[YouTube](https://www.youtube.com/watch?v=Lfl2Nj_QRXU)

上記の動画をもとに作成された画像データが、インターンシップの課題用データとして配布されました。

### Notebookの構成

| ファイル名 | 処理内容 |
|---|---|
| [01_pretreated.ipynb](./task1/notebook/01_pretreated.ipynb) | アノテーション用画像の選定、訓練・検証データの作成 |
| [02_drawing_bbox_images.ipynb](./task1/notebook/02_drawing_bbox_images.ipynb) | バウンディングボックスの描画、前処理結果の確認 |
| [03_modeling.ipynb](./task1/notebook/03_modeling.ipynb) | YAMLファイルの作成、YOLOv8のファインチューニング、追加学習 |
| [04_inference_testdata.ipynb](./task1/notebook/04_inference_testdata.ipynb) | テストデータの推論、推論結果の描画・保存 |
| [05_inference_alldata.ipynb](./task1/notebook/05_inference_alldata.ipynb) | 全画像データの推論、推論結果・画像の保存 |
| [06_make_csv.ipynb](./task1/notebook/06_make_csv.ipynb) | 正規表現によるクラス名・検出台数の抽出、CSVファイルの作成 |
| [07_count_eda.ipynb](./task1/notebook/07_count_eda.ipynb) | 車両の種類別・時間帯別の集計、探索的データ分析、可視化 |

### 開発環境

| 項目 | バージョン |
|---|---|
| Python | 3.10 |
| Ultralytics | 8.2.2 |
| PyTorch | 2.2.2 |
| torchvision | 0.17.2 |

### 環境構築

#### 1. 仮想環境の作成

Anacondaを使用する場合：

```bash
conda create -n portfolio_task1 python=3.10
conda activate portfolio_task1
```

#### 2. ライブラリのインストール

```bash
pip install matplotlib numpy pandas seaborn
pip install ultralytics==8.2.2
pip install jupyter ipykernel
```

#### 3. GPU環境の構築（GPUを使用する場合）

既存のPyTorch関連ライブラリをアンインストールします。

```bash
pip uninstall torch torchvision torchaudio
```

CUDA 12.1対応版のインストール例：

```bash
pip install torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 --index-url https://download.pytorch.org/whl/cu121
```

GPUおよびドライバーの対応状況に応じて、適切なCUDA対応版を選択してください。

参考：[PyTorch Previous Versions](https://pytorch.org/get-started/previous-versions/)

#### 4. GPUの動作確認

```python
import torch

print(torch.__version__)
print(torch.cuda.is_available())
```

`torch.cuda.is_available()`が`True`を返す場合、PyTorchからCUDA対応GPUを利用できます。

---

## Task 2: Time Series Analysis

### 課題名

広島県人口移動統計調査データを用いたコンサルテーション

### 課題の背景

広島県では、課題設定当時、人口流出超過が社会課題となっていました。

本課題では、広島県知事から人口流出の要因分析と有効な施策の提案を依頼されたという想定のもと、広島県が公開している人口移動統計調査および関連するオープンデータを用いて分析を行いました。

### 課題の目的

- 人口流出数を予測する機械学習モデルの構築
- 人口流出数の時系列的な傾向の把握
- 年齢、雇用・所得満足度、U・Iターン転入者数と人口流出数の関係性の分析
- 人口流出の抑制に向けた施策の提案

### 分析の流れ

1. オープンデータの収集
2. 年別データセットの作成
3. データの前処理・結合
4. 探索的データ分析（EDA）
5. ラグ特徴量などの特徴量エンジニアリング
6. 機械学習モデルの構築
7. 時系列を考慮した交差検証
8. ハイパーパラメータチューニング
9. 分析方針・特徴量・モデルの見直し
10. SHAPによるモデルの解釈
11. 分析結果に基づく施策提案

### 使用モデル・分析手法

| 項目 | 使用技術・手法 |
|---|---|
| 機械学習モデル | Random Forest、LightGBM |
| 特徴量エンジニアリング | ラグ特徴量、四半期情報など |
| 目的変数の前処理 | 対数変換 |
| 交差検証 | TimeSeriesSplit |
| ハイパーパラメータ探索 | GridSearchCV、RandomizedSearchCV |
| 評価指標 | RMSE、決定係数（R²） |
| モデル解釈 | SHAP |

### 分析方針と改善過程

当初は人口流入数を目的変数として分析を進めていましたが、人口流出超過という課題に対して、人口流出の抑制に着目することが重要であると考え、人口流出数を目的変数とする分析へと方針を変更しました。

また、探索的データ分析やモデルの評価結果を踏まえ、特徴量の見直し、ラグ特徴量の追加、モデルの再構築を行いました。

最終的には、機械学習モデルの予測性能だけでなく、SHAPによるモデルの解釈を通じて、人口流出に関連する要因の分析および施策の検討を行いました。

### モデルの予測結果

<p align="center">
  <img src="./figures/time_series_analysis.png" width="100%" alt="LightGBMによる人口流出数の実測値と予測値の比較">
</p>

<p align="center">
  <em>Actual vs. Predicted Values Using LightGBM</em>
</p>

LightGBMを用いて人口流出数を予測し、検証データにおける実測値と予測値を比較しました。

全体的な変動傾向を捉えている一方で、人口流出数が大きく増加する一部のデータでは予測誤差が大きく、改善の余地があります。

### 主な分析結果

- 第1四半期に人口流出数が増加する傾向を確認
- 年齢によって人口流出数への寄与傾向が異なることを確認
- U・Iターン転入者数と人口流出数の関係性を分析
- 雇用・所得満足度と人口流出数の関係性を分析
- 過去の人口流出数が予測に寄与することを確認

### 施策提案

- 人口流出が増加する第1四半期に向けた重点的な対策
- 若年層を対象としたU・Iターン促進施策
- 雇用環境および所得満足度の向上
- 人口流出の傾向を踏まえた重点的な支援

なお、機械学習モデルおよびSHAPによって得られた結果は、変数間の関係性や予測への寄与を示すものであり、因果関係を直接証明するものではありません。

詳細は[時系列分析レポート（PDF）](./task2/task2_time_series_analysis_report.pdf)を参照してください。

### 使用データ・出典

#### 1. 広島県 人口移動統計調査（乙調査）

対象データ：

- 令和6年1月～3月
- 令和5年10月～12月
- 令和4年10月～12月

使用統計表：

- 第3表：年齢階級、理由別移動者数〔試算値〕
- 第8表：年齢階級、理由別U・Iターン転入者数〔試算値〕

出典：[広島県 人口移動統計調査（乙調査）](https://www.pref.hiroshima.lg.jp/soshiki/21/otsutyousa.html)

#### 2. Well-Beingアンケート

提供元：一般社団法人スマートシティ・インスティテュート

| 項目 | 内容 |
|---|---|
| 調査名称 | Well-Beingアンケート |
| 調査区分 | 標準版・全国調査／市町村 |
| 対象年度 | 2022年、2023年 |
| 対象自治体 | 広島 |
| データ区分 | 総合・因子別データ |

出典：[Well-Being指標ダッシュボード](https://www.sci-japan.or.jp/LWCI/dashboard/r5_zenkoku_shikuchoson.html)

#### 3. 広島県 推計人口（甲調査）

使用統計表：

第5表 年齢（5歳階級）別、男女別推計人口（総数、日本人、外国人）

対象データ：

- [令和6年5月1日現在](https://www.pref.hiroshima.lg.jp/soshiki/21/jinkougepposaisin.html)
- [令和5年5月1日現在](https://www.pref.hiroshima.lg.jp/soshiki/21/jinkougepposaisinr0504.html)
- [令和4年5月1日現在](https://www.pref.hiroshima.lg.jp/soshiki/21/jinkougepposaisinr0404.html)

### Notebookの構成

分析当時の試行錯誤やモデルの改善過程を確認できるよう、複数のバージョンのNotebookを掲載しています。

#### データ収集・前処理

| ファイル名 | 処理内容 |
|---|---|
| [01_make_dataframe_2022_v3.ipynb](./task2/notebook/01_make_dataframe_2022_v3.ipynb) | 2022年の分析用データセットの作成（v3） |
| [02_make_dataframe_2023_v3.ipynb](./task2/notebook/02_make_dataframe_2023_v3.ipynb) | 2023年の分析用データセットの作成（v3） |
| [03_make_dataframe_2023_v2.ipynb](./task2/notebook/03_make_dataframe_2023_v2.ipynb) | 2023年の分析用データセットの作成（v2） |
| [04_make_dataframe_2022_v2.ipynb](./task2/notebook/04_make_dataframe_2022_v2.ipynb) | 2022年の分析用データセットの作成（v2） |

#### 探索的データ分析・モデル構築（v3）

| ファイル名 | 処理内容 |
|---|---|
| [05_eda_v3.ipynb](./task2/notebook/05_eda_v3.ipynb) | 探索的データ分析・データの可視化 |
| [06_modeling_v3.ipynb](./task2/notebook/06_modeling_v3.ipynb) | 機械学習モデルの構築・性能評価 |
| [07_make_lag.ipynb](./task2/notebook/07_make_lag.ipynb) | 時系列分析に使用するラグ特徴量の作成 |
| [08_modeling_lgb_v3.ipynb](./task2/notebook/08_modeling_lgb_v3.ipynb) | LightGBMによるモデル構築・性能評価 |

#### 探索的データ分析・モデル改善（v4）

| ファイル名 | 処理内容 |
|---|---|
| [09_eda_v4.ipynb](./task2/notebook/09_eda_v4.ipynb) | 分析方針の見直しに伴う探索的データ分析 |
| [10_modeling_v4.ipynb](./task2/notebook/10_modeling_v4.ipynb) | 機械学習モデルの再構築・性能評価 |
| [11_make_lag_v4.ipynb](./task2/notebook/11_make_lag_v4.ipynb) | ラグ特徴量の作成・見直し |
| [12_modeling_lgb_v4.ipynb](./task2/notebook/12_modeling_lgb_v4.ipynb) | LightGBMによるモデルの再構築・性能評価 |

#### 分析結果の考察

| ファイル名 | 処理内容 |
|---|---|
| [13_consideration.ipynb](./task2/notebook/13_consideration.ipynb) | 分析結果の考察・人口流出に関連する要因の検討 |
| [14_consideration2.ipynb](./task2/notebook/14_consideration2.ipynb) | 追加分析・考察・施策の検討 |

### 開発環境

- Python 3.10
- Jupyter Notebook
- NumPy
- pandas
- Matplotlib
- Seaborn
- LightGBM
- scikit-learn
- SHAP

### 環境構築

#### 1. 仮想環境の作成

Anacondaを使用する場合：

```bash
conda create -n portfolio_task2 python=3.10
conda activate portfolio_task2
```

#### 2. ライブラリのインストール

```bash
pip install matplotlib numpy pandas seaborn
pip install lightgbm scikit-learn shap
pip install jupyter ipykernel openpyxl
```

#### 3. ライブラリの動作確認

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import lightgbm as lgb
import sklearn
import shap

print(lgb.__version__)
print(sklearn.__version__)
print(shap.__version__)
```

---

## 本ポートフォリオで取り組んだ技術・業務工程

| 業務工程 | 内容 |
|---|---|
| 課題設定 | 課題の背景・目的の理解、分析方針の検討 |
| データ収集 | 画像データ、行政統計、オープンデータの収集 |
| データ前処理 | データクレンジング、データ結合、アノテーション |
| 探索的データ分析 | データの可視化、傾向・特徴の把握 |
| 特徴量エンジニアリング | ラグ特徴量などの作成 |
| モデル構築 | YOLOv8、Random Forest、LightGBM |
| モデル評価 | mAP、F1-score、RMSE、決定係数 |
| モデル改善 | ファインチューニング、ハイパーパラメータチューニング |
| モデル解釈 | SHAPによる特徴量の寄与度分析 |
| 施策提案 | 分析結果に基づく社会課題の解決策の検討 |
| レポーティング | 分析結果および施策提案のスライド作成 |

---

## Notebookの実行について

掲載しているNotebookは、インターンシップ当時の分析コードです。

実行する場合は、各課題に必要なデータセットを準備し、Notebook内のファイルパスやライブラリのバージョンを実行環境に合わせて調整してください。

---

## 成果物の公開について

本ポートフォリオは、前職から公開の許可を得たうえで、転職活動における技術力および分析経験の紹介を目的として掲載しています。