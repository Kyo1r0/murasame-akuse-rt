# ムラサメ様の髪飾りレイトレーサー
#   make              … ビルド（README と同じ g++ -O3 -march=native -fopenmp -std=c++17）
#   make ILLUST=0     … 写実寄りモード（イラスト風の陰影・輪郭を使わない計算）でビルド
#   make METAL_FRESNEL=0 … 金のフレネルを従来の Schlick 近似に（1 = 導体フレネル【既定】、2 = 実測の金の n,k）
#   make METAL_MS=0   … 粗い金属のマルチスキャッタリング補正を切る（1 = 補正あり【既定】）
#   make DISPERSION=1 … 宝石の分散（R/G/B の3波長で屈折率を変える。虹色のきらめき）を有効に（既定 0）
#   make furnace      … 白い炉のテスト（GGX が失うエネルギー E(μ) と、補正後に 1 に戻るかを表示）
#   make PIXEL_FILTER=3 … ピクセルフィルタ（0 = Box【既定】、1 = Tent、2 = Gaussian、3 = Blackman-Harris）
#   make DENOISE=1 … 描画後に À-Trous デノイズをかける（既定 0 = かけない）
#   make ILLUST=0 COAT_QMIN=0 … 写実モードで塗膜の層を選ぶ確率の下限（既定 0.5 で分散が約 1/8 に。0 = 従来の q = F）
#   make ILLUST=0 COAT_NEE=1 … 写実モードの塗膜でキー/リムの山を直接狙う NEE + MIS（既定 0。塗膜が粗いときに効く）
#   make ILLUST=0 COAT_NEE=1 COAT_MIS_BETA=2 … NEE の MIS をパワー・ヒューリスティックに（1 = バランス【既定】。COAT_SPLIT=1 と組むと少し良い）
#   make ILLUST=0 COAT_NEE=1 COAT_NEE_RATIO=0.5 … 塗膜の山がライトの山より鋭い（2α√e < 0.5）ライトは NEE しない（既定 0 = いつも NEE）
#   make ILLUST=0 COAT_SPLIT=1 … 写実モードで最初の面の塗膜と下の色の両方を追う（二択の分散を消す splitting、既定 0）
#   make SAMPLER=2 … ピクセル内のサンプル位置を低差異列に（0 = 乱数【既定】、1 = R2 列、2 = Sobol + Owen スクランブル）
#   make LIGHT_BUFFER=0 … キー/リムの影レイを従来どおり BVH で判定（1 = ライトバッファ【既定】。画像は同じで、影レイが速い）
#   make icon         … 低解像度のお試しアイコン（8spp 256x256、test-icon.png）
#   make full         … 低解像度のお試し全体（8spp 200x300、test-full.png）
#   make heatmap      … BVH 走査コストのヒートマップ（test-heatmap.png）
#   make clean        … バイナリとお試し画像を消す
# スレッド数は OMP_NUM_THREADS=8 make icon のように環境変数で。

CXX      ?= g++
CXXFLAGS ?= -O3 -march=native -fopenmp -std=c++17
ILLUST   ?= 1
METAL_FRESNEL ?= 1
METAL_MS ?= 1
DISPERSION ?= 0
PIXEL_FILTER ?= 0
DENOISE  ?= 0
SAMPLER  ?= 0
COAT_QMIN ?= 0.5
COAT_NEE ?= 0
COAT_SPLIT ?= 0
COAT_MIS_BETA ?= 1
COAT_NEE_RATIO ?= 0
LIGHT_BUFFER ?= 1
SPP      ?= 8
TARGET   := raytracer

# ILLUST や METAL_FRESNEL、PIXEL_FILTER、DENOISE、SAMPLER などを変えたら作り直す（前回のビルド設定をファイルに残して比べる）
BUILD_CFG := .build-config
DEFS      := -DMURASAME_ILLUST=$(ILLUST) -DMURASAME_METAL_FRESNEL=$(METAL_FRESNEL) -DMURASAME_METAL_MS=$(METAL_MS) -DMURASAME_DISPERSION=$(DISPERSION) -DMURASAME_PIXEL_FILTER=$(PIXEL_FILTER) -DMURASAME_DENOISE=$(DENOISE) -DMURASAME_SAMPLER=$(SAMPLER) -DMURASAME_COAT_QMIN=$(COAT_QMIN) -DMURASAME_COAT_NEE=$(COAT_NEE) -DMURASAME_COAT_SPLIT=$(COAT_SPLIT) -DMURASAME_COAT_MIS_BETA=$(COAT_MIS_BETA) -DMURASAME_COAT_NEE_RATIO=$(COAT_NEE_RATIO) -DMURASAME_LIGHT_BUFFER=$(LIGHT_BUFFER)
CFG_NOW   := $(CXX) $(CXXFLAGS) $(DEFS)
$(shell [ "$$(cat $(BUILD_CFG) 2>/dev/null)" = "$(CFG_NOW)" ] || echo "$(CFG_NOW)" > $(BUILD_CFG))

.PHONY: all icon full heatmap furnace clean

all: $(TARGET)

$(TARGET): main.cpp tiny_obj_loader.h stb_image_write.h $(BUILD_CFG)
	$(CXX) $(CXXFLAGS) $(DEFS) main.cpp -o $@

icon: $(TARGET)
	./$(TARGET) $(SPP) 256 256 icon -o test-icon.png

full: $(TARGET)
	./$(TARGET) $(SPP) 200 300 -o test-full.png

heatmap: $(TARGET)
	./$(TARGET) 4 256 256 icon --heatmap -o test-heatmap.png

furnace: main.cpp
	$(CXX) $(CXXFLAGS) -DMURASAME_FURNACE_TEST main.cpp -o furnace-test && ./furnace-test

clean:
	rm -f $(TARGET) furnace-test $(BUILD_CFG) test-icon.png test-full.png test-heatmap.png
