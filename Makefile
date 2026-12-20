# ムラサメ様の髪飾りレイトレーサー
#   make              … ビルド（README と同じ g++ -O3 -march=native -fopenmp -std=c++17）
#   make ILLUST=0     … 写実寄りモード（イラスト風の陰影・輪郭を使わない計算）でビルド
#   make METAL_FRESNEL=0 … 金のフレネルを従来の Schlick 近似に（1 = 導体フレネル【既定】、2 = 実測の金の n,k）
#   make PIXEL_FILTER=3 … ピクセルフィルタ（0 = Box【既定】、1 = Tent、2 = Gaussian、3 = Blackman-Harris）
#   make icon         … 低解像度のお試しアイコン（8spp 256x256、test-icon.png）
#   make full         … 低解像度のお試し全体（8spp 200x300、test-full.png）
#   make heatmap      … BVH 走査コストのヒートマップ（test-heatmap.png）
#   make clean        … バイナリとお試し画像を消す
# スレッド数は OMP_NUM_THREADS=8 make icon のように環境変数で。

CXX      ?= g++
CXXFLAGS ?= -O3 -march=native -fopenmp -std=c++17
ILLUST   ?= 1
METAL_FRESNEL ?= 1
PIXEL_FILTER ?= 0
SPP      ?= 8
TARGET   := raytracer

# ILLUST や METAL_FRESNEL、PIXEL_FILTER を変えたら作り直す（前回のビルド設定をファイルに残して比べる）
BUILD_CFG := .build-config
DEFS      := -DMURASAME_ILLUST=$(ILLUST) -DMURASAME_METAL_FRESNEL=$(METAL_FRESNEL) -DMURASAME_PIXEL_FILTER=$(PIXEL_FILTER)
CFG_NOW   := $(CXX) $(CXXFLAGS) $(DEFS)
$(shell [ "$$(cat $(BUILD_CFG) 2>/dev/null)" = "$(CFG_NOW)" ] || echo "$(CFG_NOW)" > $(BUILD_CFG))

.PHONY: all icon full heatmap clean

all: $(TARGET)

$(TARGET): main.cpp tiny_obj_loader.h stb_image_write.h $(BUILD_CFG)
	$(CXX) $(CXXFLAGS) $(DEFS) main.cpp -o $@

icon: $(TARGET)
	./$(TARGET) $(SPP) 256 256 icon -o test-icon.png

full: $(TARGET)
	./$(TARGET) $(SPP) 200 300 -o test-full.png

heatmap: $(TARGET)
	./$(TARGET) 4 256 256 icon --heatmap -o test-heatmap.png

clean:
	rm -f $(TARGET) $(BUILD_CFG) test-icon.png test-full.png test-heatmap.png
