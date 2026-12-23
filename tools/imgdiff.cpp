// imgdiff — レンダリング結果どうしを数字で比べる小さな道具
//
//   使い方: ./imgdiff 正解.png 比べる.png [比べる2.png ...] [オプション]
//     -o diff.png     差の大きさを色にした画像を書き出す（比べる画像が1枚のときだけ）
//     --bg R,G,B      正解と比べる画像の両方でこの色（sRGB 0〜255）のピクセルを数えない
//                     （アイコンの単色背景を除いて「モデルの所だけ」の誤差を見る。例: --bg 204,230,199）
//     --scale S       差の画像で「黄色」にする差の大きさ（既定: 差のあるピクセルの上位 1%）
//     --csv           表ではなく CSV で出す（スプレッドシートやグラフ用）
//
//   出す数字（すべて 8bit sRGB の 0〜255 の値で計算）:
//     RMSE   … 差の2乗平均の平方根（3チャンネルまとめて）。小さいほど似ている
//     PSNR   … 20·log10(255 / RMSE) [dB]。大きいほど似ている（完全一致は inf）
//     MAE    … 差の絶対値の平均
//     max    … いちばん大きい差（どこか1ピクセルでも大きく違うと増える）
//     diff%  … 1チャンネルでも値が違うピクセルの割合
//     SSIM   … 明るさ（Y = 0.299R + 0.587G + 0.114B）の構造の似かた（Wang et al. 2004、
//               11x11 のガウス窓 σ=1.5。scikit-image の gaussian_weights=True と同じ定義）。1 で完全一致
//
//   終わりのコード: すべて完全一致なら 0、どれかが違えば 1、エラーは 2（cmp と同じ）
//
//   ビルド: make -C tools（または g++ -O3 -std=c++17 tools/imgdiff.cpp -o tools/imgdiff）
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../stb_image_write.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

struct Image {
    int w = 0, h = 0;
    std::vector<unsigned char> px;   // RGB 3チャンネル
    std::string name;
};

static bool load(const std::string& path, Image& img) {
    int n = 0;
    unsigned char* data = stbi_load(path.c_str(), &img.w, &img.h, &n, 3);   // RGBA でも RGB にそろえる
    if (!data) {
        std::fprintf(stderr, "読み込めません: %s（%s）\n", path.c_str(), stbi_failure_reason());
        return false;
    }
    img.px.assign(data, data + (size_t)img.w * img.h * 3);
    img.name = path;
    stbi_image_free(data);
    return true;
}

static double luma(const unsigned char* p) { return 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]; }

// ガウス窓での SSIM マップ（窓は分離できるので横 → 縦の2回に分けて畳み込む）
//   SSIM = (2μxμy + C1)(2σxy + C2) / ((μx² + μy² + C1)(σx² + σy² + C2))
//   画像の端は鏡のように折り返す（scikit-image の mode='reflect' と同じ）。平均は窓が収まる内側だけで取る
static std::vector<double> ssim_map(const Image& a, const Image& b) {
    const int W = a.w, H = a.h, R = 5;   // 半径 5 = 11x11 の窓
    const double sigma = 1.5;
    double g[2 * R + 1], gs = 0;
    for (int i = -R; i <= R; ++i) gs += g[i + R] = std::exp(-0.5 * i * i / (sigma * sigma));
    for (double& v : g) v /= gs;

    const size_t N = (size_t)W * H;
    // 5つの量（x, y, x², y², xy）をまとめて畳み込む
    std::vector<double> src(N * 5), tmp(N * 5), dst(N * 5);
    for (size_t i = 0; i < N; ++i) {
        double x = luma(&a.px[i * 3]), y = luma(&b.px[i * 3]);
        double* s = &src[i * 5];
        s[0] = x; s[1] = y; s[2] = x * x; s[3] = y * y; s[4] = x * y;
    }
    auto refl = [](int i, int n) {   // scipy の 'reflect'（端のピクセルも繰り返して折り返す: dcba|abcd|dcba）
        if (n == 1) return 0;
        while (i < 0 || i >= n) i = i < 0 ? -i - 1 : 2 * n - i - 1;
        return i;
    };
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            for (int k = 0; k < 5; ++k) {
                double acc = 0;
                for (int i = -R; i <= R; ++i) acc += g[i + R] * src[((size_t)y * W + refl(x + i, W)) * 5 + k];
                tmp[((size_t)y * W + x) * 5 + k] = acc;
            }
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            for (int k = 0; k < 5; ++k) {
                double acc = 0;
                for (int i = -R; i <= R; ++i) acc += g[i + R] * tmp[((size_t)refl(y + i, H) * W + x) * 5 + k];
                dst[((size_t)y * W + x) * 5 + k] = acc;
            }
    const double C1 = (0.01 * 255) * (0.01 * 255), C2 = (0.03 * 255) * (0.03 * 255);
    std::vector<double> m(N);
    for (size_t i = 0; i < N; ++i) {
        const double* d = &dst[i * 5];
        double mx = d[0], my = d[1];
        double vx = d[2] - mx * mx, vy = d[3] - my * my, cxy = d[4] - mx * my;
        m[i] = ((2 * mx * my + C1) * (2 * cxy + C2)) / ((mx * mx + my * my + C1) * (vx + vy + C2));
    }
    return m;
}

// 0〜1 の値を viridis 風の色に（main.cpp の --heatmap と同じ目盛り）
static void heat_color(double t, unsigned char* out) {
    static const double stops[5][3] = {
        {68, 1, 84}, {59, 82, 139}, {33, 145, 140}, {94, 201, 98}, {253, 231, 37}};
    t = std::clamp(t, 0.0, 1.0) * 4.0;
    int i = std::min(3, (int)t);
    double f = t - i;
    for (int c = 0; c < 3; ++c) out[c] = (unsigned char)(stops[i][c] + (stops[i + 1][c] - stops[i][c]) * f + 0.5);
}

struct Result {
    double rmse = 0, psnr = 0, mae = 0, ssim = 0, diff_ratio = 0;
    int max_diff = 0;
    size_t counted = 0;
};

static Result compare(const Image& ref, const Image& img, const int* bg, std::vector<double>* per_pixel) {
    const size_t N = (size_t)ref.w * ref.h;
    auto is_bg = [&](size_t i) {
        if (!bg) return false;
        const unsigned char* p = &ref.px[i * 3];
        const unsigned char* q = &img.px[i * 3];
        return p[0] == bg[0] && p[1] == bg[1] && p[2] == bg[2] && q[0] == bg[0] && q[1] == bg[1] && q[2] == bg[2];
    };
    Result r;
    double se = 0, ae = 0;
    size_t ndiff = 0;
    if (per_pixel) per_pixel->assign(N, -1.0);   // -1 = 数えないピクセル
    for (size_t i = 0; i < N; ++i) {
        if (is_bg(i)) continue;
        ++r.counted;
        int dmax = 0;
        double d2 = 0;
        for (int c = 0; c < 3; ++c) {
            int d = std::abs((int)ref.px[i * 3 + c] - (int)img.px[i * 3 + c]);
            se += (double)d * d; ae += d; d2 += (double)d * d;
            dmax = std::max(dmax, d);
        }
        r.max_diff = std::max(r.max_diff, dmax);
        if (dmax > 0) ++ndiff;
        if (per_pixel) (*per_pixel)[i] = std::sqrt(d2 / 3.0);   // そのピクセルの RMS の差
    }
    if (r.counted == 0) { r.ssim = 1; return r; }
    r.rmse = std::sqrt(se / (r.counted * 3.0));
    r.mae = ae / (r.counted * 3.0);
    r.psnr = r.rmse > 0 ? 20.0 * std::log10(255.0 / r.rmse) : INFINITY;
    r.diff_ratio = (double)ndiff / r.counted;

    // SSIM は窓が画像に収まる内側（端から 5 ピクセル）で、数えるピクセルだけ平均する
    std::vector<double> m = ssim_map(ref, img);
    double s = 0;
    size_t n = 0;
    const int pad = 5;
    for (int y = pad; y < ref.h - pad; ++y)
        for (int x = pad; x < ref.w - pad; ++x) {
            size_t i = (size_t)y * ref.w + x;
            if (is_bg(i)) continue;
            s += m[i]; ++n;
        }
    r.ssim = n ? s / n : 1.0;
    return r;
}

static void usage() {
    std::fprintf(stderr,
        "使い方: imgdiff 正解.png 比べる.png [比べる2.png ...] [-o diff.png] [--bg R,G,B] [--scale S] [--csv]\n"
        "  例: imgdiff ref-1024spp.png spp16.png --bg 204,230,199\n"
        "      imgdiff ref.png spp4.png spp8.png spp16.png spp32.png --csv > curve.csv\n");
}

int main(int argc, char** argv) {
    std::vector<std::string> files;
    std::string out_path;
    bool csv = false, has_bg = false;
    int bg[3] = {0, 0, 0};
    double scale = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* what) {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s のあとに値を書いてください\n", what); std::exit(2); }
            return std::string(argv[++i]);
        };
        if (a == "-o") out_path = need("-o");
        else if (a == "--csv") csv = true;
        else if (a == "--scale") scale = std::atof(need("--scale").c_str());
        else if (a == "--bg") {
            std::string v = need("--bg");
            if (std::sscanf(v.c_str(), "%d,%d,%d", &bg[0], &bg[1], &bg[2]) != 3) {
                std::fprintf(stderr, "--bg は R,G,B の形で（例: --bg 204,230,199）\n");
                return 2;
            }
            has_bg = true;
        } else if (a == "-h" || a == "--help") { usage(); return 0; }
        else files.push_back(a);
    }
    if (files.size() < 2) { usage(); return 2; }
    if (!out_path.empty() && files.size() != 2) {
        std::fprintf(stderr, "-o は比べる画像が1枚のときだけ使えます\n");
        return 2;
    }

    Image ref;
    if (!load(files[0], ref)) return 2;
    if (csv) std::printf("file,rmse,psnr_db,mae,max,diff_ratio,ssim,pixels\n");
    else std::printf("正解: %s（%dx%d%s）\n%-36s %8s %8s %8s %5s %8s %8s\n", ref.name.c_str(), ref.w, ref.h,
                     has_bg ? "、背景色を除く" : "", "画像", "RMSE", "PSNR", "MAE", "max", "diff%", "SSIM");
    bool all_same = true;
    for (size_t f = 1; f < files.size(); ++f) {
        Image img;
        if (!load(files[f], img)) return 2;
        if (img.w != ref.w || img.h != ref.h) {
            std::fprintf(stderr, "大きさが違います: %s は %dx%d（正解は %dx%d）\n",
                         img.name.c_str(), img.w, img.h, ref.w, ref.h);
            return 2;
        }
        std::vector<double> per;
        Result r = compare(ref, img, has_bg ? bg : nullptr, out_path.empty() ? nullptr : &per);
        if (r.max_diff > 0) all_same = false;
        if (csv)
            std::printf("%s,%.4f,%.3f,%.4f,%d,%.6f,%.6f,%zu\n", img.name.c_str(), r.rmse, r.psnr, r.mae,
                        r.max_diff, r.diff_ratio, r.ssim, r.counted);
        else if (r.max_diff == 0)
            std::printf("%-36s 完全一致（%zu ピクセル）\n", img.name.c_str(), r.counted);
        else
            std::printf("%-36s %8.3f %6.2fdB %8.3f %5d %7.2f%% %8.5f\n", img.name.c_str(), r.rmse, r.psnr,
                        r.mae, r.max_diff, r.diff_ratio * 100, r.ssim);

        if (!out_path.empty()) {
            // 差の画像: 差が 0 の所は正解を暗い白黒で（どこの話か分かるように）、差がある所は viridis で
            //   目盛りは既定で「差のあるピクセル」の上位 1% を黄色に（main.cpp の --heatmap と同じ考え方）
            double s = scale;
            if (s <= 0) {
                std::vector<double> nz;
                for (double v : per) if (v > 0) nz.push_back(v);
                if (!nz.empty()) {
                    size_t k = std::min(nz.size() - 1, (size_t)(nz.size() * 0.99));
                    std::nth_element(nz.begin(), nz.begin() + k, nz.end());
                    s = nz[k];
                }
                s = std::max(s, 1.0);
            }
            std::vector<unsigned char> out((size_t)ref.w * ref.h * 3);
            for (size_t i = 0; i < per.size(); ++i) {
                unsigned char* o = &out[i * 3];
                if (per[i] > 0) heat_color(per[i] / s, o);
                else {
                    unsigned char gray = (unsigned char)(luma(&ref.px[i * 3]) * 0.3 + 0.5);
                    o[0] = o[1] = o[2] = gray;
                }
            }
            if (!stbi_write_png(out_path.c_str(), ref.w, ref.h, 3, out.data(), ref.w * 3)) {
                std::fprintf(stderr, "PNG の書き出しに失敗しました: %s\n", out_path.c_str());
                return 2;
            }
            std::fprintf(stderr, "差の画像: %s（黄色 = 差 %.1f 以上、灰色 = 差なし）\n", out_path.c_str(), s);
        }
    }
    return all_same ? 0 : 1;
}
