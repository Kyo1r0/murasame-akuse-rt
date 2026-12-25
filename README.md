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

Makefile でも同じようにビルドできます（`make` / `make icon` / `make ILLUST=0` で写実モード、`make METAL_FRESNEL=0` で金を従来の Schlick 近似に、`make METAL_MS=0` で粗い金属の補正を切る、`make DISPERSION=0（既定オンを切る）` で宝石の分散（虹色）、`make PIXEL_FILTER=3` でピクセルフィルタを Blackman-Harris に（0 = Box【既定】/ 1 = Tent / 2 = Gaussian）、`make ILLUST=0 DENOISE=1` で描画後に À-Trous デノイズ、`make SAMPLER=0（既定は2）` でピクセル内のサンプル位置を低差異列（Sobol + Owen スクランブル。1 = R2 列、0 = 乱数【既定】）に、`make furnace` で白い炉テスト、`make clean`）。
