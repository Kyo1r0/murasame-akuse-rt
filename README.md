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

Makefile でも同じようにビルドできます（`make` / `make icon` / `make ILLUST=0` で写実モード、`make METAL_FRESNEL=0` で金を従来の Schlick 近似に、`make ILLUST=0 DENOISE=1` で描画後に À-Trous デノイズ、`make clean`）。
