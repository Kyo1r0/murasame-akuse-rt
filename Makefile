# ムラサメ様の髪飾りレイトレーサー
#   make              … ビルド（README と同じ g++ -O3 -march=native -fopenmp -std=c++17）
#   make ILLUST=0     … 写実寄りモード（イラスト風の陰影・輪郭を使わない計算）でビルド
#   make icon         … 低解像度のお試しアイコン（8spp 256x256、test-icon.png）
#   make full         … 低解像度のお試し全体（8spp 200x300、test-full.png）
#   make heatmap      … BVH 走査コストのヒートマップ（test-heatmap.png）
#   make clean        … バイナリとお試し画像を消す
# スレッド数は OMP_NUM_THREADS=8 make icon のように環境変数で。

CXX      ?= g++
CXXFLAGS ?= -O3 -march=native -fopenmp -std=c++17
ILLUST   ?= 1
SPP      ?= 8
TARGET   := raytracer

# ILLUST を変えたら作り直す（前回のビルド設定をファイルに残して比べる）
BUILD_CFG := .build-config
CFG_NOW   := $(CXX) $(CXXFLAGS) -DMURASAME_ILLUST=$(ILLUST)
$(shell [ "$$(cat $(BUILD_CFG) 2>/dev/null)" = "$(CFG_NOW)" ] || echo "$(CFG_NOW)" > $(BUILD_CFG))

.PHONY: all icon full heatmap clean

all: $(TARGET)

$(TARGET): main.cpp tiny_obj_loader.h stb_image_write.h $(BUILD_CFG)
	$(CXX) $(CXXFLAGS) -DMURASAME_ILLUST=$(ILLUST) main.cpp -o $@

icon: $(TARGET)
	./$(TARGET) $(SPP) 256 256 icon -o test-icon.png

full: $(TARGET)
	./$(TARGET) $(SPP) 200 300 -o test-full.png

heatmap: $(TARGET)
	./$(TARGET) 4 256 256 icon --heatmap -o test-heatmap.png

clean:
	rm -f $(TARGET) $(BUILD_CFG) test-icon.png test-full.png test-heatmap.png
