# 道具のビルド（リポジトリ直下から make -C tools）
#   imgdiff … 2枚の PNG を RMSE / PSNR / SSIM で比べ、差の画像を出す（使い方は imgdiff.cpp の先頭）
CXX      ?= g++
CXXFLAGS ?= -O2 -std=c++17

.PHONY: all clean
all: imgdiff

imgdiff: imgdiff.cpp stb_image.h ../stb_image_write.h
	$(CXX) $(CXXFLAGS) imgdiff.cpp -o $@

clean:
	rm -f imgdiff
