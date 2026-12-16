# silhouette-mosaic(日本語)

白黒の影絵の動画を、ふつうの絵の足し算と引き算で作り直すツールです。詳細は英語の [README](README.md) を参照してください。

動画: [YouTube](https://youtu.be/Ryw6ny3tgbM)

## 使い方

Python 3.10 以上と [ffmpeg](https://ffmpeg.org/) が必要です(Windows は `winget install Gyan.FFmpeg`)。

```bash
git clone https://github.com/Darekorrre/silhouette-mosaic
cd silhouette-mosaic
python -m venv .venv
.venv\Scripts\activate           # macOS / Linux: source .venv/bin/activate
pip install -e .
python demo/fetch.py             # マイブリッジの馬の連続写真 + メトロポリタン美術館の絵 300 枚(CC0)
python silhouette_mosaic.py demo/images/horse demo/images/library -o demo/out --fps 12
python make_video.py demo/out
```

`demo/out/mosaic.mp4` に動画が出力されます。出力例は [demo/samples](demo/samples/) にあります。

CUDA 版の [PyTorch](https://pytorch.org/get-started/locally/) が入っていて GPU が使える場合は GPU で、そうでない場合は numpy(CPU)で計算します。

## 補足

- 1 コマごとに、絵を最大 40 枚選び、色ごとの重み(マイナスあり)で足し引きして影絵に近づけます。
- 動画は *Bad Apple!!* の PV(6,572 コマ)とボカロ曲のサムネ 786 枚で、全コマを GPU で計算しました。このリポジトリは、同じ手順を 1 ファイルにまとめた汎用版です。
- 動画のコードでは、境目からの距離の計算に誤りがあり(どの画素も 0 になっていた)、境目の重みが効いていませんでした。このリポジトリでは直しています。そのため Match の値は動画より厳しい数字になります。
- 動画で使ったツールをそのまま公開しています。コードの大部分は [Claude](https://claude.com/claude-code) で書きました。Issue と PR は歓迎します。個人の片手間の物なので、返信は遅くなることがあります。
- 動画などで使った場合は、このリポジトリか動画へのリンクをいただけるとうれしいです。

## ライセンス

[MIT](LICENSE)。デモの素材はパブリックドメイン / CC0 です。
