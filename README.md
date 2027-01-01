# ムラサメ様の髪飾りをレイトレーシングでつくりたい



最低限必要そうなコマンド

```
grep -m1 "model name" /proc/cpuinfo
lscpu | grep -E "Thread|Core|Socket"
```




```
g++ -O3 -march=native -fopenmp -std=c++17 main.cpp -o raytracer

OMP_NUM_THREADS= 4
./raytracer 48 1024 1024 icon
```

Makefile でも同じようにビルドできます（`make` / `make icon` / `make ILLUST=0` で写実モード、`make METAL_FRESNEL=0` で金を従来の Schlick 近似に、`make METAL_MS=0` で粗い金属の補正を切る、`make DISPERSION=1` で宝石の分散（虹色）、`make PIXEL_FILTER=3` でピクセルフィルタを Blackman-Harris に（0 = Box【既定】/ 1 = Tent / 2 = Gaussian）、`make ILLUST=0 DENOISE=1` で描画後に À-Trous デノイズ、`make ILLUST=0 COAT_QMIN=0` で写実モードの塗膜の選び方を従来の「確率 = フレネル」に戻す（既定 0.5 は塗膜を選ぶ確率を上げて重みで割り戻し、白い粒を減らす）、`make ILLUST=0 COAT_NEE=1` で塗膜の反射でキー/リムの山を直接狙う NEE + MIS（既定 0。塗膜が粗いときに効く。`COAT_NEE_RATIO=0.5` で塗膜がライトの山よりずっと鋭い所は NEE をしない自動切り替え、`COAT_MIS_BETA=2` で MIS をパワー・ヒューリスティックに）、`make ILLUST=0 COAT_SPLIT=1` で最初の面の塗膜と下の色の両方を追う splitting（既定 0。同じ SPP で RMSE 約 1/4）、`make SAMPLER=2` でピクセル内のサンプル位置を低差異列（Sobol + Owen スクランブル。1 = R2 列、0 = 乱数【既定】）に、`make LIGHT_BUFFER=0` でキー/リムの影レイを従来どおり BVH で判定（既定 1 = ライトバッファで速く判定。画像は同じ）、`make furnace` で白い炉テスト、`make clean`）。

実行時のオプション（`-o`、`--camera`、`--presplit`、`--path-stats`、`--seed` など）は `main.cpp` の `main()` の先頭のコメントにまとめてあります。`--seed N` は乱数の種を変えるだけ（既定 1337 = 従来どおりの画像）で、収束の計測で「別の乱数で作った正解画像」を作るときに使います。
