# NUT Sensor Server — 深層学習により人間行動認識デモ

スマートフォンで取得したセンサ時系列データから、人の動作と向きを推定する **人間行動認識（Human Activity Recognition: HAR）** プロジェクトです。

Transformer モデルで推論した結果を、の波形とともにリアルタイムで表示します。


## デモ動画

[行動認識デモを見る](introduce_resource/行動認識デモ.mp4)

実際の動作と、加速度の変化・モデルの予測を並べたデモです。歩行やジャンプなどに伴う波形と予測表示の変化を確認できます。

## 主な機能

- スマートフォンから送信されたセンサデータの TCP 受信
- Transformer による動作・方向の推定
- 加速度 XYZ と日本語の予測ラベルのリアルタイム表示
- 合成データを利用したデータ読み込み・学習処理の確認

| 認識対象 | クラス |
| --- | --- |
| 動作 | 立つ、フラフラ、しゃがむ、跳ぶ、歩く、走る |
| 方向 | 左右それぞれ 45°・90°・135°、None（方向動作なし） |

モデルは起動時に一度読み込み、以降の推論で再利用します。入力は 20 サンプルの加速度 XYZ・角速度 XYZ の 6 チャネルです。

## 実行環境
| ライブラリ               | バージョン               |
|---------------------|---------------------|
| Python              | 3.12 推奨             |
| PyTorch             | 2.8.0               |
| その他                 | requirements.txtに参照 |

## セットアップ

以下のコマンドは、ダウンロードまたはクローンしたプロジェクトのルートディレクトリで実行します。

### 1. 仮想環境を作成する

macOS / Linux：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows（PowerShell）：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. 学習済みモデルを配置する

リアルタイム認識には次の 2 ファイルが必要です。

```text
model/
├── Transformer_ACTION.pth
└── Transformer_DIRECTION.pth
```

モデルの重みは `.gitignore` の対象であり、GitHub からコードを取得するだけでは配置されません。対応する学習済み重みを別途用意してください。ファイル名を変更した場合は、`train/action/predict.py` の `MODEL_SPECS` も合わせて変更します。

挙手モデルの重み `Transformer_RAISE_HAND.pth` は、通常のサーバ起動には不要です。

### 3. 接続先 IP を設定する

`config.example.ini` を `config.ini` にコピーします。既に `config.ini` がある場合は、そのファイルを編集してください。

macOS / Linux：

```bash
cp config.example.ini config.ini
```

Windows（PowerShell）：

```powershell
Copy-Item config.example.ini config.ini
```

使用する OS のセクションに、サーバを動かす PC の LAN 内 IP アドレスを設定します。

```ini
[Mac]
ip = 127.0.0.1

[Linux]
ip = 127.0.0.1

[Windows]
ip = 127.0.0.1
```

`127.0.0.1` は同じ PC からの接続確認用です。スマートフォンから接続する場合は該当欄を PC の LAN 内 IP に変更し、スマートフォンと PC を同じネットワークに接続してください。ポート番号は **8081** です。

`config.ini` がない場合は `config.example.ini` を読み込みます。本機固有の IP を含む `config.ini` は Git の管理対象外です。

## 起動方法

仮想環境を有効にして、プロジェクトのルートから実行します。

```bash
python run_server.py
```

```text
Server started at <設定した IP>:8081, waiting for connections...
```

このメッセージが表示されたら、スマートフォン側の送信クライアントを設定した IP・ポートに接続します。センサデータの受信後、加速度波形と動作・方向の予測ラベルが表示されます。終了する場合はターミナルで `Ctrl+C` を押します。

このリポジトリはサーバ側の実装です。スマートフォン側のセンサ取得・送信アプリは別途必要です。また、サーバはクライアントからの接続とデータ送信を待つため、起動だけでデモ動画や dummy CSV が自動再生・送信されることはありません。

## dummy データについて

```text
data/dummy_data/
├── action.csv                 # 動作ラベル用の合成データ
└── direction_raise_hand.csv   # 方向・挙手ラベル用の合成データ
```

実測データは公開用の合成データに置き換え済みです。これらの CSV に含まれるセンサ値・時刻・被験者番号は合成値であり、実際の個人や収集記録を表しません。データ読み込みコードはこのディレクトリを参照します。リアルタイム推論そのものは CSV を使用しません。

動作モデルの学習処理を確認する場合は、次のコマンドを使用します。

```bash
python -m train.action.train_transformer_action
```

**学習完了時には対応するローカルのモデル重みを上書きします。必要な重みは事前に別途保存してください。** dummy データによる学習結果は、実際の行動認識性能を示すものではありません。

## ディレクトリ構成

```text
.
├── run_server.py                   # 起動用エントリポイント
├── config.example.ini              # IP 設定の例
├── requirements.txt                # 依存パッケージ
├── socket/socket_server.py         # TCP サーバ・リアルタイム処理
├── train/action/
│   ├── predict.py                  # モデル読み込み・動作と方向の推論
│   ├── train_transformer_action.py
│   ├── train_transformer_direction.py
│   └── train_transformer_raise_hand.py
├── transformer/transformer.py      # Transformer ネットワーク
├── datareader/                     # dummy データの読み込み
├── data/dummy_data/                # 公開用合成データ
├── model/                         # ローカルのモデル重み（Git 管理対象外）
├── utils/                         # ラベル・設定・描画など
└── introduce_resource/            # デモ動画
```

## 起動時の確認事項

- **`FileNotFoundError`：** `model/` に必要な重みがあるか、`MODEL_SPECS` とファイル名が一致するか確認してください。
- **IP のバインドに失敗する：** `config.ini` の IP が現在の PC に割り当てられているか確認してください。
- **スマートフォンが接続できない：** 同一ネットワーク、接続先 IP、ポート 8081、PC 側のファイアウォール設定を確認してください。
- **日本語が表示されない：** `japanize-matplotlib` をインストールした仮想環境で起動してください。
