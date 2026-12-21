# NUT Sensor Server — 深層学習により人間行動認識デモ

スマートフォンで取得したセンサ時系列データから、人の動作と向きを推定する **人間行動認識（Human Activity Recognition: HAR）** プロジェクトです。

Transformer モデルで推論した結果をリアルタイムで表示します。


## デモ動画

[行動認識デモを見る](introduce_resource/行動認識デモ.mp4)

## 主な機能

- スマートフォンから送信されたセンサデータ（加速度、角速度）を受信
- Transformer による動作・左右方向の推定

| 認識対象 | クラス |
| --- | --- |
| 動作 | 立つ、フラフラ、しゃがむ、跳ぶ、歩く、走る |
| 方向 | 左右それぞれ 45°・90°・135°、None（方向動作なし） |

## 実行環境
| ライブラリ               | バージョン             |
|---------------------|-------------------|
| Python              | 3.12              |
| PyTorch             | 2.8.0             |
| その他                 | requirements.txtに参照 |

## セットアップ

### 1. 仮想環境を作成する

macOS / Linux：
```bash（Linux/MacOS）
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. 学習済みモデルを確認する

```text
model/
├── Transformer_ACTION.pth
└── Transformer_DIRECTION.pth
```

### 3. 接続先 IP を設定する

設定ファイル`config.ini`を確認し、 使用する OS のセクションに、 サーバを動かす PC の LAN 内 IP アドレスを設定する。

## 起動方法

```bash
python run_server.py
```

```text
Server started at <IP>:8081, waiting for connections...
```

このメッセージが表示されたら、スマートフォン側の送信クライアントを設定した IP・ポートに接続します。センサデータの受信後、加速度波形と動作・方向の予測ラベルが表示されます。

## モデル学習について

### 学習用のデータ（ダミーデータ）

```text
data/dummy_data/
├── action.csv                 # 動作ラベル用のデータ（ダミーデータ）
└── direction_raise_hand.csv   # 方向・挙手ラベル用のデータ（ダミーデータ）
```

### 新しいモデルをトレーニングする
```bash
python -m train.action.train_transformer_action
```

## ディレクトリ構成

```text
.
├── run_server.py                   # 起動用エントリポイント
├── config.ini              　　　　　# IP 設定
├── requirements.txt                # プロジェクトパッケージリスト
├── socket/socket_server.py         # TCP サーバ
├── train/action/
│   ├── predict.py                  # モデル読み込み・動作と方向の推論
│   ├── train_transformer_action.py　　　 # 行動認識モデル学習のソース(一般行動)
│   ├── train_transformer_direction.py　 # 行動認識モデル学習のソース(左右確認)
│   └── train_transformer_raise_hand.py　# 行動認識モデル学習のソース(挙手)
├── transformer/transformer.py      # Transformer
├── datareader/                     # dummy データの読み込み
├── data/dummy_data/               
├── model/                         # 学習済みモデル
├── utils/                         # ツール・設定・描画など
└── introduce_resource/            # デモ動画資材
```
## 姉妹プロジェクト

