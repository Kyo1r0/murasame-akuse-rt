# tools — レンダラーのまわりの小さな道具

## imgdiff（画像どうしを数字で比べる）

```
make -C tools
tools/imgdiff 正解.png 比べる.png [比べる2.png ...] [-o diff.png] [--bg R,G,B] [--scale S] [--csv]
```

- RMSE / PSNR / MAE / 最大の差 / 違うピクセルの割合 / SSIM を出す。完全一致なら「完全一致」と出て終了コード 0（`cmp` の代わりにも使える）。
- `--bg 204,230,199` … アイコンの背景色のピクセルを数えない（モデルの所だけの誤差）。
- `-o diff.png` … 差の大きさを viridis 色で描いた画像（差なしは暗い白黒）。
- `--csv` … 収束の曲線を作るときに。

収束の計測の例（SPP を変えて、高 SPP の画像を正解にする）:

```
make
./raytracer 1024 256 256 icon -o ref.png
for s in 4 8 16 32 64 256; do ./raytracer $s 256 256 icon -o spp$s.png; done
tools/imgdiff ref.png spp4.png spp8.png spp16.png spp32.png spp64.png spp256.png --bg 204,230,199 --csv > curve.csv
```

`stb_image.h` は https://github.com/nothings/stb の v2.34（public domain / MIT）をそのまま置いています。
