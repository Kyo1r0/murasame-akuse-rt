#define TINYOBJLOADER_IMPLEMENTATION
#include "tiny_obj_loader.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>
#include <omp.h>

constexpr double PI = 3.14159265358979323846;
constexpr double INF = std::numeric_limits<double>::infinity();

struct Vec3 {
    double x, y, z;
    Vec3(double v = 0) : x(v), y(v), z(v) {}
    Vec3(double x, double y, double z) : x(x), y(y), z(z) {}
    Vec3 operator+(const Vec3& b) const { return {x + b.x, y + b.y, z + b.z}; }
    Vec3 operator-(const Vec3& b) const { return {x - b.x, y - b.y, z - b.z}; }
    Vec3 operator-() const { return {-x, -y, -z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    Vec3 operator*(const Vec3& b) const { return {x * b.x, y * b.y, z * b.z}; }
    Vec3 operator/(double s) const { return {x / s, y / s, z / s}; }
    double dot(const Vec3& b) const { return x * b.x + y * b.y + z * b.z; }
    Vec3 cross(const Vec3& b) const {
        return {y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x};
    }
    double length() const { return std::sqrt(dot(*this)); }
    Vec3 normalize() const { double l = length(); return l > 0 ? (*this) / l : Vec3(0); }
    double operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
};

struct Ray { Vec3 o, d; };

struct Material {
    Vec3 color{0.8};
    double metallic = 0.0;
    double roughness = 0.4;
    double transmission = 0.0;
    double ior = 1.5;
    double clearcoat = 0.5;   // 表面のツヤ（エナメル感）の強さ
};

struct Triangle {
    Vec3 v0, v1, v2;
    Vec3 n0, n1, n2;
    int mat_id;
    int group = 0;   // 1 = 蝶の板（イラスト風の帯ハイライトを描く）
    int obj = 0;     // 輪郭線用のオブジェクト番号（蝶のピンクと紫は同じ番号）
    Vec3 centroid() const { return (v0 + v1 + v2) / 3.0; }
};

struct AABB {
    Vec3 bmin{INF}, bmax{-INF};
    void expand(const Vec3& p) {
        bmin = {std::min(bmin.x, p.x), std::min(bmin.y, p.y), std::min(bmin.z, p.z)};
        bmax = {std::max(bmax.x, p.x), std::max(bmax.y, p.y), std::max(bmax.z, p.z)};
    }
    void expand(const AABB& box) { expand(box.bmin); expand(box.bmax); }
    bool hit(const Ray& r, double t_min, double t_max) const {
        for (int a = 0; a < 3; ++a) {
            double invD = 1.0 / r.d[a];
            double t0 = (bmin[a] - r.o[a]) * invD;
            double t1 = (bmax[a] - r.o[a]) * invD;
            if (invD < 0.0) std::swap(t0, t1);
            t_min = t0 > t_min ? t0 : t_min;
            t_max = t1 < t_max ? t1 : t_max;
            if (t_max < t_min) return false;
        }
        return true;
    }
};

struct HitRecord {
    double t = INF;
    Vec3 pos, normal, geo_normal;
    int mat_id = 0;
    int group = 0;
    int obj = -1;
};

// Möller–Trumbore 法による高速レイ・三角形交差判定
bool intersect_triangle(const Ray& r, const Triangle& tri, double t_max, HitRecord& rec) {
    Vec3 e1 = tri.v1 - tri.v0;
    Vec3 e2 = tri.v2 - tri.v0;
    Vec3 h = r.d.cross(e2);
    double a = e1.dot(h);
    if (std::abs(a) < 1e-12) return false;
    double f = 1.0 / a;
    Vec3 s = r.o - tri.v0;
    double u = f * s.dot(h);
    if (u < 0.0 || u > 1.0) return false;
    Vec3 q = s.cross(e1);
    double v = f * r.d.dot(q);
    if (v < 0.0 || u + v > 1.0) return false;
    double t = f * e2.dot(q);
    if (t > 1e-6 && t < t_max) {
        rec.t = t;
        rec.pos = r.o + r.d * t;
        double w = 1.0 - u - v;
        rec.geo_normal = e1.cross(e2).normalize();
        Vec3 sn = (tri.n0 * w + tri.n1 * u + tri.n2 * v).normalize();
        // スムーズ法線が面と逆向きなら面法線を使う（黒い斑点対策）
        if (sn.dot(rec.geo_normal) < 0) sn = -sn;
        rec.normal = sn;
        rec.mat_id = tri.mat_id;
        rec.group = tri.group;
        rec.obj = tri.obj;
        return true;
    }
    return false;
}

// BVH (Bounding Volume Hierarchy)
struct BVHNode {
    AABB box;
    int left = -1, right = -1;
    int start = 0, count = 0;
};

class BVH {
public:
    std::vector<Triangle> tris;
    std::vector<BVHNode> nodes;

    void build(std::vector<Triangle>&& input_tris) {
        tris = std::move(input_tris);
        nodes.reserve(tris.size() * 2);
        build_recursive(0, (int)tris.size());
    }

    bool hit(const Ray& r, HitRecord& rec) const {
        return hit_node(0, r, rec);
    }

private:
    int build_recursive(int start, int end) {
        int node_idx = (int)nodes.size();
        nodes.emplace_back();
        AABB box;
        for (int i = start; i < end; ++i) {
            box.expand(tris[i].v0);
            box.expand(tris[i].v1);
            box.expand(tris[i].v2);
        }
        nodes[node_idx].box = box;
        int count = end - start;
        if (count <= 4) {
            nodes[node_idx].start = start;
            nodes[node_idx].count = count;
            return node_idx;
        }
        Vec3 extent = box.bmax - box.bmin;
        int axis = (extent.x > extent.y && extent.x > extent.z) ? 0 : (extent.y > extent.z ? 1 : 2);
        int mid = (start + end) / 2;
        std::nth_element(tris.begin() + start, tris.begin() + mid, tris.begin() + end,
            [axis](const Triangle& a, const Triangle& b) {
                return a.centroid()[axis] < b.centroid()[axis];
            });
        int l = build_recursive(start, mid);
        int r = build_recursive(mid, end);
        nodes[node_idx].left = l;
        nodes[node_idx].right = r;
        return node_idx;
    }

    bool hit_node(int idx, const Ray& r, HitRecord& rec) const {
        const auto& node = nodes[idx];
        if (!node.box.hit(r, 1e-6, rec.t)) return false;
        if (node.count > 0) {
            bool any_hit = false;
            for (int i = 0; i < node.count; ++i) {
                if (intersect_triangle(r, tris[node.start + i], rec.t, rec)) any_hit = true;
            }
            return any_hit;
        }
        bool h1 = hit_node(node.left, r, rec);
        bool h2 = hit_node(node.right, r, rec);
        return h1 || h2;
    }
};

// 乱数ユーティリティ
struct RNG {
    std::mt19937_64 gen;
    std::uniform_real_distribution<double> dist{0.0, 1.0};
    RNG(uint64_t seed) : gen(seed) {}
    double next() { return dist(gen); }
    Vec3 in_unit_sphere() {
        while (true) {
            Vec3 p(next() * 2 - 1, next() * 2 - 1, next() * 2 - 1);
            if (p.dot(p) < 1.0) return p;
        }
    }
};

Vec3 reflect(const Vec3& v, const Vec3& n) { return v - n * (2.0 * v.dot(n)); }

bool refract(const Vec3& uv, const Vec3& n, double etai_over_etat, Vec3& refracted) {
    double cos_theta = std::min((-uv).dot(n), 1.0);
    Vec3 r_out_perp = (uv + n * cos_theta) * etai_over_etat;
    double k = 1.0 - r_out_perp.dot(r_out_perp);
    if (k < 0.0) return false;
    refracted = r_out_perp - n * std::sqrt(k);
    return true;
}

// Schlick 近似（ref_idx は相対屈折率 n1/n2 でも n2/n1 でも同じ R0 になる）
double schlick(double cosine, double ref_idx) {
    double r0 = (1.0 - ref_idx) / (1.0 + ref_idx);
    r0 = r0 * r0;
    return r0 + (1.0 - r0) * std::pow(1.0 - cosine, 5.0);
}

// sRGB (0-255) → リニア色。画面で選んだ色をそのまま使えるようにする
Vec3 srgb(int r, int g, int b) {
    auto f = [](int c) { return std::pow(c / 255.0, 2.2); };
    return {f(r), f(g), f(b)};
}

// ===== 調整用パラメータ =====
constexpr double ENV_SKY      = 0.60;  // 背景の明るさ（上げると全体が白っぽくなる）
constexpr double ENV_KEY      = 6.5;   // キーライトの強さ
constexpr double ENV_RIM      = 2.2;   // リムライトの強さ
constexpr double EXPOSURE     = 1.25;  // 露出
constexpr double SATURATION   = 1.10;  // 彩度（1.0 で無補正）
// ===== イラスト風の見た目 =====
constexpr bool   ILLUST        = true;   // false で従来の写実寄りの計算
constexpr double TOON_SOFT     = 0.06;   // 明暗の境目のぼかし幅（小さいほどパキッと2段階）
constexpr double SHADOW_LEVEL  = 0.0;    // 陰の側に残すキーライトの割合（0〜1）
constexpr double HL_SIZE_DEG   = 7.0;    // ハイライトの大きさ（角度）
constexpr double HL_SOFT_DEG   = 1.2;    // ハイライトの縁のぼかし
constexpr double HL_STRENGTH   = 1.6;    // ハイライトの明るさ
const Vec3 KEY_DIR = Vec3(0.6, 0.7, 0.8).normalize();   // キーライトの向き（右上手前から）
const Vec3 RIM_DIR = Vec3(-0.8, 0.2, 0.4).normalize();  // リムライトの向き（左から）
// 蝶の板のハイライト：羽を斜めに横切る白い帯（イラストでよくある描き方）
constexpr double BAND_ANGLE_DEG = 28.0;   // 帯の傾き（蝶の横方向から反時計回り）
constexpr double BAND_OFFSET    = 0.28;   // 帯の位置（蝶の中心から上へ、蝶の半分の大きさに対する割合）
constexpr double BAND_WIDTH     = 0.06;   // 帯の太さ（同上）
constexpr double BAND_SOFT      = 0.025;  // 帯の縁のぼかし
constexpr double BAND_STRENGTH  = 0.40;   // 帯の明るさ
// ===== リアル（物理ベース）の設定：ILLUST = false のとき使う =====
constexpr double LIGHT_ANGLE_DEG  = 6.0;    // ライトの見かけの大きさ（大きいほど影のふちがやわらかい）
// キーライトは左上から。右上からだと、平らな蝶にちょうど映り込んで真っ白に飛ぶため（撮影でも避ける配置）
const Vec3 REAL_KEY_DIR = Vec3(-0.45, 0.85, 0.45).normalize();
constexpr double KEY_IRR = ENV_KEY * 2.0 * PI / 25.0;   // キーライトの明るさ（以前の空のライトと同じ明るさに換算）
constexpr double RIM_IRR = ENV_RIM * 2.0 * PI / 9.0;    // リムライトの明るさ
// ソフトボックス：大きな四角い光。平らなツヤ面にきれいな映り込みを作る（商品撮影の定番）
const Vec3 SOFTBOX_DIR = Vec3(0.30, 0.62, 0.72).normalize();
constexpr double SOFTBOX_HALF_W_DEG = 14.0;   // 横の大きさ（半分）
constexpr double SOFTBOX_HALF_H_DEG = 7.0;    // 縦の大きさ（半分）
constexpr double SOFTBOX_L = 1.3;             // 明るさ

// 輪郭線
constexpr bool   OUTLINE        = ILLUST;   // 輪郭線はイラスト風のときだけ
constexpr int    OUTLINE_RGB[3] = {48, 22, 64};   // 線の色（濃い紫）sRGB
constexpr double OUTLINE_WIDTH  = 1.0 / 450.0;    // 線の太さ（画像の幅に対する割合）
constexpr double OUTLINE_DEPTH  = 0.04;           // 奥行きがこの割合以上ずれたら線を引く（重なった部品の境目）
// 蝶の板の平面（main で三角形から計算する）
Vec3 BF_C, BF_N, BF_U, BF_V;
double BF_HALF = 1.0;

// このOBJは「-Z が上・+Y が正面」で書き出されているので Y-up に回転する
// （Blender 書き出し時に Forward/Up を直した場合は false に）
constexpr bool   FIX_ORIENTATION = true;
constexpr double PATTERN_THICKEN = 1.0;   // 蝶の模様を本体から浮かせる倍率（Blender側で手前に出したので 1.0 でOK）
// ===== カメラ（構図）の設定 =====
struct CamParams {
    double yaw_deg;      // 左右の振り（＋で右から見る）
    double pitch_deg;    // 上下の振り（＋で少し上から）
    double roll_deg;     // 画面内の傾き（0でまっすぐ）
    double margin;       // 余白（1.0 でぎりぎり）
    double fov_deg;      // 縦の画角（狭いほど望遠で歪みが少ない）
    double shift_x;      // 構図の左右（＋で被写体が左へ、−で右へ）。範囲の幅に対する割合
    double shift_y;      // 構図の上下（＋で被写体が下へ、−で上へ）。範囲の高さに対する割合
    bool   frame_butterfly;  // true=蝶だけに合わせる / false=全体（リボンの端まで）に合わせる
};
// 通常モード：参考画像のように、蝶とリボンの蝶結び・垂れた端まで入れた縦長の構図
constexpr CamParams FULL_CAM = {18.0, 22.0, 0.0, 1.14, 32.0, 0.03, 0.0, false};

// ===== アイコンモード（./raytracer SPP 幅 高さ icon で有効） =====
constexpr double ICON_YAW_DEG   = 18.0;   // 左右の振り（＋で右から見る）
constexpr double ICON_PITCH_DEG = 22.0;   // 上下の振り（＋で少し上から）
constexpr double ICON_ROLL_DEG  = -8.0;   // 画面内の傾き（0でまっすぐ）
constexpr double ICON_MARGIN    = 1.45;   // 余白（SNSは丸く切り抜かれるので 1.3〜1.5）
constexpr double ICON_FOV_DEG   = 30.0;   // 画角（狭いほど望遠で歪みが少ない）
constexpr double ICON_SHIFT_Y   = -0.05;   // 構図の上下（＋で蝶が下がる、−で上がる）
constexpr bool   ICON_FRAME_BUTTERFLY = true;  // true=蝶を大きく / false=鎖の先まで全部
constexpr int    ICON_BG[3] = {204, 230, 199}; // 背景色 sRGB（ムラサメの髪っぽい淡い緑）
constexpr CamParams ICON_CAM = {ICON_YAW_DEG, ICON_PITCH_DEG, ICON_ROLL_DEG, ICON_MARGIN,
                                ICON_FOV_DEG, 0.0, ICON_SHIFT_Y, ICON_FRAME_BUTTERFLY};

inline Vec3 orient(const Vec3& p) {
    return FIX_ORIENTATION ? Vec3(p.x, -p.z, p.y) : p;
}

// スタジオ風HDRI環境の簡易プロシージャル光源（ハイライトが綺麗に映える）
// with_lights=false のときは空のグラデーションだけ返す（ライトは直接計算するので二重に数えない）
Vec3 sample_environment(const Vec3& dir, bool with_lights = true, bool with_softbox = true) {
    Vec3 d = dir.normalize();
    // 右上からの強いキーライト（金のビーズと蝶のベベルにハイライトを作る）
    double key = with_lights ? std::pow(std::max(0.0, d.dot(KEY_DIR)), 24.0) * ENV_KEY : 0.0;
    // 左側からの柔らかいリムライト
    double rim = with_lights ? std::pow(std::max(0.0, d.dot(RIM_DIR)), 8.0) * ENV_RIM : 0.0;
    // 全体の優しいグラデーション背景（色を濁らせないよう、ほぼ無彩色に）
    double t = 0.5 * (d.y + 1.0);
    Vec3 sky = Vec3(0.96, 0.95, 0.98) * t + Vec3(0.70, 0.68, 0.74) * (1.0 - t);
    Vec3 env = sky * ENV_SKY + Vec3(1.0, 0.96, 0.90) * key + Vec3(0.85, 0.90, 1.0) * rim;
    // リアル：ソフトボックス（ライトの直接計算には入れず、映り込みと照り返しだけで効く）
    if (!ILLUST && with_softbox) {
        double c = d.dot(SOFTBOX_DIR);
        if (c > 0.0) {
            Vec3 su = SOFTBOX_DIR.cross(Vec3(0, 1, 0)).normalize();
            Vec3 sv = su.cross(SOFTBOX_DIR);
            double x = d.dot(su) / c, y = d.dot(sv) / c;
            if (std::abs(x) < std::tan(SOFTBOX_HALF_W_DEG * PI / 180.0) &&
                std::abs(y) < std::tan(SOFTBOX_HALF_H_DEG * PI / 180.0))
                env = env + Vec3(1.0, 0.98, 0.96) * SOFTBOX_L;
        }
    }
    return env;
}

// モンテカルロ・パストレーシング本体
double smoothstep(double e0, double e1, double x) {
    double t = std::clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// ---- 物理ベースの反射（GGX マイクロファセット）----
double ggx_D(double nh, double a2) {
    double d = nh * nh * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}
double smith_G1(double x, double a2) {
    return 2.0 * x / (x + std::sqrt(a2 + (1.0 - a2) * x * x));
}
Vec3 fresnel_schlick(const Vec3& F0, double c) {
    double m = std::pow(1.0 - std::clamp(c, 0.0, 1.0), 5.0);
    return F0 + (Vec3(1.0) - F0) * m;
}
void make_basis(const Vec3& n, Vec3& t, Vec3& b) {
    Vec3 a = std::abs(n.x) > 0.9 ? Vec3(0, 1, 0) : Vec3(1, 0, 0);
    t = a.cross(n).normalize();
    b = n.cross(t);
}
// 向き d を中心に、角度 ang の円錐の中からランダムな向き（大きさのあるライト用）
Vec3 cone_dir(const Vec3& d, double ang, RNG& rng) {
    double cmax = std::cos(ang);
    double z = 1.0 - rng.next() * (1.0 - cmax);
    double s = std::sqrt(std::max(0.0, 1.0 - z * z));
    double phi = 2.0 * PI * rng.next();
    Vec3 t, b;
    make_basis(d, t, b);
    return (t * (std::cos(phi) * s) + b * (std::sin(phi) * s) + d * z).normalize();
}

// 光源の方向に何もなければ true（影の判定）
bool visible(const BVH& bvh, const Vec3& p, const Vec3& dir) {
    HitRecord tmp;
    return !bvh.hit({p, dir}, tmp);
}

Vec3 trace(Ray r, const BVH& bvh, const std::vector<Material>& mats, RNG& rng, int max_depth) {
    Vec3 throughput(1.0);
    Vec3 radiance(0.0);
    bool specular_path = true;   // カメラから直接 or 鏡面反射で来た光線か
    bool glossy_bounce = true;   // リアル：直前がツヤの反射か（ソフトボックスの形はツヤにだけ映す）

    for (int depth = 0; depth < max_depth; ++depth) {
        HitRecord rec;
        if (!bvh.hit(r, rec)) {
            // 拡散反射のあとはライトを直接計算済みなので、空だけを足す（粒の原因だった二重カウントを防ぐ）
            radiance = radiance + throughput * sample_environment(r.d, specular_path, glossy_bounce);
            break;
        }

        const Material& mat = mats[rec.mat_id];
        Vec3 unit_d = r.d.normalize();
        bool front_face = unit_d.dot(rec.geo_normal) < 0;
        Vec3 n  = front_face ? rec.normal : -rec.normal;
        Vec3 gn = front_face ? rec.geo_normal : -rec.geo_normal;
        Vec3 p_off = rec.pos + gn * 1e-4;

        // 蝶の板：斜めの白い帯（表側だけ）
        if (ILLUST && depth == 0 && rec.group == 1 && n.dot(BF_N) > 0.0) {
            Vec3 q = rec.pos - BF_C;
            double u = q.dot(BF_U) / BF_HALF, v = q.dot(BF_V) / BF_HALF;
            double a = BAND_ANGLE_DEG * PI / 180.0;
            double along  =  u * std::cos(a) + v * std::sin(a);
            double across = -u * std::sin(a) + v * std::cos(a) - BAND_OFFSET;
            double band = 1.0 - smoothstep(BAND_WIDTH - BAND_SOFT, BAND_WIDTH + BAND_SOFT, std::abs(across));
            band *= 1.0 - smoothstep(0.75, 1.0, std::abs(along));     // 帯の両端は細く消える
            radiance = radiance + throughput * Vec3(1.0) * (band * BAND_STRENGTH * mat.clearcoat);
        }
        // 丸い面（ビーズ・鈴）：縁のはっきりした白い点を、カメラから最初に当たった面にだけ描く
        if (ILLUST && depth == 0 && rec.group == 0 && mat.transmission == 0.0 && (mat.clearcoat > 0.0 || mat.metallic > 0.0)) {
            Vec3 h = (KEY_DIR - unit_d).normalize();
            double c = n.dot(h);
            double hl = smoothstep(std::cos((HL_SIZE_DEG + HL_SOFT_DEG) * PI / 180.0),
                                   std::cos((HL_SIZE_DEG - HL_SOFT_DEG) * PI / 180.0), c);
            if (hl > 0.0 && n.dot(KEY_DIR) > 0.0 && visible(bvh, p_off, KEY_DIR)) {
                double k = HL_STRENGTH * (mat.metallic > 0.0 ? 1.0 : mat.clearcoat);
                Vec3 tint = mat.metallic > 0.0 ? (mat.color + Vec3(1.0)) * 0.5 : Vec3(1.0);
                radiance = radiance + throughput * tint * (hl * k);
            }
        }

        // 1. ガラス・宝石の屈折（スネルの法則 + フレネル反射）
        if (mat.transmission > 0.0 && rng.next() < mat.transmission) {
            double ratio = front_face ? (1.0 / mat.ior) : mat.ior;
            double cos_theta = std::min((-unit_d).dot(n), 1.0);
            double sin_theta = std::sqrt(std::max(0.0, 1.0 - cos_theta * cos_theta));
            Vec3 next_dir;
            bool reflected = false;
            if (ratio * sin_theta > 1.0 || schlick(cos_theta, ratio) > rng.next()
                || !refract(unit_d, n, ratio, next_dir)) {
                next_dir = reflect(unit_d, n);
                reflected = true;
            }
            next_dir = (next_dir + rng.in_unit_sphere() * (mat.roughness * 0.2)).normalize();
            // 色が付くのは中に入るときだけ（出るときにも掛けると濃く濁る）
            if (!reflected && front_face) throughput = throughput * mat.color;
            Vec3 offset = (next_dir.dot(gn) > 0 ? gn : -gn) * 1e-4;
            r = {rec.pos + offset, next_dir};
            specular_path = true;
        }
        // 2R. リアル：GGX の反射（金属＝色付きの鏡面、それ以外＝色の付いた下地＋透明なツヤの層）
        else if (!ILLUST) {
            Vec3 v = -unit_d;
            double nv = std::max(1e-4, n.dot(v));
            bool metal = mat.metallic > 0.5;
            double rough = std::max(0.03, mat.roughness);
            double a2 = rough * rough * rough * rough;          // alpha = rough^2
            Vec3 F0 = metal ? mat.color : Vec3(0.04);           // 樹脂・エナメル・塗装は屈折率 1.5 相当
            Vec3 Fv = fresnel_schlick(F0, nv);
            Vec3 kd = metal ? Vec3(0.0) : mat.color * (1.0 - Fv.x);   // ツヤで反射しなかった分が下地に入る

            // (a) ライトを直接計算（拡散もツヤも）。ライトに大きさを持たせて影のふちをやわらかく
            auto direct = [&](const Vec3& ldir, double irr, const Vec3& lcol) {
                Vec3 l = cone_dir(ldir, LIGHT_ANGLE_DEG * PI / 180.0, rng);
                double nl = n.dot(l);
                if (nl <= 0.0 || gn.dot(l) <= 0.0 || !visible(bvh, p_off, l)) return;
                Vec3 h = (v + l).normalize();
                double nh = std::max(0.0, n.dot(h)), vh = std::max(0.0, v.dot(h));
                Vec3 F = fresnel_schlick(F0, vh);
                double D = ggx_D(nh, a2);
                double G = smith_G1(nl, a2) * smith_G1(nv, a2);
                Vec3 spec = F * (D * G / (4.0 * nl * nv));
                Vec3 diff = kd * (1.0 / PI);
                radiance = radiance + throughput * lcol * (spec + diff) * (nl * irr);
            };
            direct(REAL_KEY_DIR, KEY_IRR, Vec3(1.0, 0.96, 0.90));
            direct(RIM_DIR, RIM_IRR, Vec3(0.85, 0.90, 1.0));
            // ソフトボックスの光：マットな下地にはここで直接（向きと面積から明るさを換算）
            {
                static const double sb_omega = 4.0 * std::tan(SOFTBOX_HALF_W_DEG * PI / 180.0)
                                                   * std::tan(SOFTBOX_HALF_H_DEG * PI / 180.0);
                double nl = n.dot(SOFTBOX_DIR);
                if (!metal && nl > 0.0 && visible(bvh, p_off, SOFTBOX_DIR))
                    radiance = radiance + throughput * kd * (1.0 / PI) * Vec3(1.0, 0.98, 0.96) * (SOFTBOX_L * sb_omega * nl);
            }

            // (b) 次の向きを選ぶ：ツヤ（GGX の分布に従う）か拡散（cos 分布）
            double p_spec = metal ? 1.0 : std::clamp(Fv.x * 2.0 + 0.15, 0.15, 0.85);
            Vec3 l;
            if (rng.next() < p_spec) {
                double u1 = rng.next(), u2 = rng.next();
                double cos_t = std::sqrt((1.0 - u2) / (1.0 + (a2 - 1.0) * u2));
                double sin_t = std::sqrt(std::max(0.0, 1.0 - cos_t * cos_t));
                double phi = 2.0 * PI * u1;
                Vec3 t, b;
                make_basis(n, t, b);
                Vec3 h = (t * (std::cos(phi) * sin_t) + b * (std::sin(phi) * sin_t) + n * cos_t).normalize();
                l = h * (2.0 * v.dot(h)) - v;
                double nl = n.dot(l);
                if (nl <= 0.0 || gn.dot(l) <= 0.0) break;
                double nh = std::max(1e-6, n.dot(h)), vh = std::max(0.0, v.dot(h));
                Vec3 F = fresnel_schlick(F0, vh);
                double G = smith_G1(nl, a2) * smith_G1(nv, a2);
                throughput = throughput * F * (G * vh / (nv * nh) / p_spec);
                glossy_bounce = true;
            } else {
                l = (n + rng.in_unit_sphere().normalize()).normalize();
                if (gn.dot(l) <= 0.0) l = gn;
                throughput = throughput * kd / (1.0 - p_spec);
                glossy_bounce = false;
            }
            r = {p_off, l};
            specular_path = false;      // ライトは直接計算済みなので、空にはライトを映さない
        }
        // 2. 金属反射（金のビーズ鎖など）
        else if (mat.metallic > rng.next()) {
            Vec3 reflected = reflect(unit_d, n);
            Vec3 next_dir = (reflected + rng.in_unit_sphere() * mat.roughness).normalize();
            if (next_dir.dot(gn) <= 0) break;
            throughput = throughput * mat.color;
            r = {rec.pos + gn * 1e-4, next_dir};
            specular_path = true;
        }
        // 3. 拡散反射（ランバートBRDF + クリアコート風スペキュラ）
        else {
            double fresnel = schlick(std::max(0.0, (-unit_d).dot(n)), 1.45);
            // イラスト風ではツヤは直接描いたハイライトで表すので、確率的な映り込みはしない
            if (!ILLUST && rng.next() < fresnel * mat.clearcoat) {
                // ツヤ成分：白い映り込み（色は掛けない）
                Vec3 next_dir = (reflect(unit_d, n) + rng.in_unit_sphere() * (mat.roughness * 0.5)).normalize();
                if (next_dir.dot(gn) <= 0) break;
                r = {rec.pos + gn * 1e-4, next_dir};
                // イラスト風ではハイライトを直接描くので、ツヤの映り込みには空だけを映す（白い粒の原因を断つ）
                specular_path = !ILLUST;
            } else {
                // ライトを直接計算する（キー：イラスト風に明暗2段階、リム：やわらかく）
                // 光の強さは、以前の「空のライト」と同じ明るさになるように換算している
                double ndk = n.dot(KEY_DIR);
                double key = ILLUST ? SHADOW_LEVEL + (1.0 - SHADOW_LEVEL) * smoothstep(0.0, TOON_SOFT, ndk)
                                    : std::max(0.0, ndk);
                if (key > 0.0 && ndk > -TOON_SOFT && !visible(bvh, p_off, KEY_DIR)) key *= SHADOW_LEVEL;
                double ndr = n.dot(RIM_DIR);
                double rim = (ndr > 0.0 && visible(bvh, p_off, RIM_DIR)) ? ndr : 0.0;
                Vec3 direct = Vec3(1.0, 0.96, 0.90) * (ENV_KEY * 2.0 / 25.0 * key)
                            + Vec3(0.85, 0.90, 1.0) * (ENV_RIM * 2.0 / 9.0 * rim);
                if (ILLUST) {
                    // 空からの環境光も直接計算して、ここで打ち切る（面どうしの照り返しは省く）
                    //   → 色がべったり・ノイズがほぼ出ない・速い
                    double t = 0.5 * (n.y + 1.0);
                    Vec3 sky = (Vec3(0.96, 0.95, 0.98) * t + Vec3(0.70, 0.68, 0.74) * (1.0 - t)) * ENV_SKY;
                    radiance = radiance + throughput * mat.color * (direct + sky);
                    break;
                }
                radiance = radiance + throughput * mat.color * direct;

                Vec3 next_dir = (n + rng.in_unit_sphere().normalize()).normalize();
                if (next_dir.dot(gn) <= 0) next_dir = gn;
                throughput = throughput * mat.color;
                r = {rec.pos + gn * 1e-4, next_dir};
                specular_path = false;
            }
        }

        // ロシアンルーレット打ち切り
        if (depth > 3) {
            double p = std::min(0.95, std::max({throughput.x, throughput.y, throughput.z}));
            if (rng.next() > p) break;
            throughput = throughput / p;
        }
    }
    return radiance;
}

// ACES Filmic（Narkowicz 近似）トーンマッピング
double aces(double x) {
    const double a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return std::clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

int main(int argc, char** argv) {
    // 使い方: ./render [SPP] [幅] [高さ] [icon]
    //   例: ./render 256 800 1200        … 従来どおり全体（日時-murasame.png）
    //       ./render 512 1024 1024 icon  … SNSアイコン（日時-murasame-icon.png）
    int SPP = argc > 1 ? std::atoi(argv[1]) : 128;
    int W   = argc > 2 ? std::atoi(argv[2]) : 800;
    int H   = argc > 3 ? std::atoi(argv[3]) : 1200;
    bool ICON = argc > 4 && std::string(argv[4]) == "icon";

    tinyobj::ObjReaderConfig reader_config;
    reader_config.mtl_search_path = "./";
    tinyobj::ObjReader reader;

    if (!reader.ParseFromFile("murasame_kamikazari.obj", reader_config)) {
        std::cerr << "OBJ読み込みエラー: " << reader.Error() << std::endl;
        return 1;
    }

    const auto& attrib = reader.GetAttrib();
    const auto& shapes = reader.GetShapes();
    const auto& obj_mats = reader.GetMaterials();

    // マテリアル名に応じて色と物理パラメータを割り当て
    // （MTL の Kd が灰色のままでも、ここで参考画像に近い色になる）
    std::vector<Material> mats;
    for (const auto& m : obj_mats) {
        Material mat;
        const std::string& name = m.name;
        auto has = [&](const char* s) { return name.find(s) != std::string::npos; };

        if (has("Gold")) {
            // 金ビーズ：金属は color がそのまま反射色になる
            mat.color = Vec3(1.00, 0.66, 0.22);
            mat.metallic = 1.0; mat.roughness = 0.18;
        } else if (has("Gem")) {
            // ピンクの宝石（透過）
            mat.color = srgb(245, 150, 200);
            mat.transmission = 0.92; mat.roughness = 0.03; mat.ior = 1.65;
        } else if (has("Butterfly_Purple")) {
            // 蝶の本体：濃い紫のエナメル（不透明）
            mat.color = srgb(52, 28, 92);
            mat.roughness = 0.12; mat.clearcoat = 0.8;
        } else if (has("Butterfly_Pink")) {
            // 蝶の模様：明るい赤紫
            mat.color = srgb(190, 80, 165);
            mat.roughness = 0.15; mat.clearcoat = 0.8;
        } else if (has("Bell")) {
            // 鈴：紫
            mat.color = srgb(58, 32, 100);
            mat.roughness = 0.15; mat.clearcoat = 0.8;
        } else if (has("Ribbon")) {
            // リボン：ワインレッド〜マゼンタ（布っぽく少しマット）
            mat.color = srgb(125, 25, 72);
            mat.roughness = 0.5; mat.clearcoat = 0.3;
        } else {
            mat.color = {m.diffuse[0], m.diffuse[1], m.diffuse[2]};
            mat.roughness = 0.45;
        }
        std::cout << "Material: " << name << std::endl;
        mats.push_back(mat);
    }
    if (mats.empty()) mats.push_back(Material{});

    std::vector<Triangle> tris;
    AABB scene_box;
    AABB butterfly_box;   // 蝶本体だけの範囲（アイコンの構図用）
    int shape_index = 0;
    for (const auto& shape : shapes) {
        bool is_butterfly = shape.name.find("Butterfly") != std::string::npos;
        int obj_id = is_butterfly ? 1 : 2 + shape_index;
        ++shape_index;
        size_t index_offset = 0;
        // 蝶の模様メッシュが本体の内側に埋まっているので、厚み方向に少し膨らませて表面に出す
        // （Blender 側で模様を本体より厚くすれば不要）
        double thick = (shape.name.find("Butterfly_Pattern") != std::string::npos) ? PATTERN_THICKEN : 1.0;
        for (size_t f = 0; f < shape.mesh.num_face_vertices.size(); f++) {
            int fv = shape.mesh.num_face_vertices[f];
            if (fv != 3) { index_offset += fv; continue; }  // 三角形以外はスキップ
            Triangle tri;
            Vec3* vs[3] = {&tri.v0, &tri.v1, &tri.v2};
            Vec3* ns[3] = {&tri.n0, &tri.n1, &tri.n2};
            for (int v = 0; v < 3; v++) {
                tinyobj::index_t idx = shape.mesh.indices[index_offset + v];
                *vs[v] = orient({
                    attrib.vertices[3 * idx.vertex_index + 0],
                    attrib.vertices[3 * idx.vertex_index + 1] * thick,
                    attrib.vertices[3 * idx.vertex_index + 2]
                });
                scene_box.expand(*vs[v]);
                if (is_butterfly) butterfly_box.expand(*vs[v]);
                if (idx.normal_index >= 0) {
                    *ns[v] = orient({
                        attrib.normals[3 * idx.normal_index + 0],
                        attrib.normals[3 * idx.normal_index + 1],
                        attrib.normals[3 * idx.normal_index + 2]
                    });
                }
            }
            if (tri.n0.length() == 0 || tri.n1.length() == 0 || tri.n2.length() == 0) {
                Vec3 fn = (tri.v1 - tri.v0).cross(tri.v2 - tri.v0).normalize();
                tri.n0 = tri.n1 = tri.n2 = fn;
            }
            int mid = shape.mesh.material_ids[f];
            tri.mat_id = (mid >= 0 && mid < (int)mats.size()) ? mid : 0;
            tri.group = is_butterfly ? 1 : 0;
            tri.obj = obj_id;
            tris.push_back(tri);
            index_offset += 3;
        }
    }

    std::cout << "Loaded triangles: " << tris.size() << std::endl;
    // 蝶の板の平面（中心・法線・面内の向き）を三角形から求める（帯ハイライト用）
    {
        Vec3 nsum(0), csum(0);
        double asum = 0;
        for (const auto& t : tris) {
            if (t.group != 1) continue;
            Vec3 c = (t.v1 - t.v0).cross(t.v2 - t.v0);
            double area = c.length() * 0.5;
            if (area <= 0) continue;
            Vec3 fn = c / (2.0 * area);
            if (fn.z < 0) fn = -fn;            // 表（手前）向きにそろえる
            nsum = nsum + fn * area;
            csum = csum + t.centroid() * area;
            asum += area;
        }
        if (asum > 0) {
            BF_N = nsum.normalize();
            BF_C = csum / asum;
            BF_V = (Vec3(0, 1, 0) - BF_N * BF_N.y).normalize();
            BF_U = BF_V.cross(BF_N).normalize();
            Vec3 sz = butterfly_box.bmax - butterfly_box.bmin;
            BF_HALF = std::max(sz.x, sz.y) * 0.5;
        }
    }
    BVH bvh;
    bvh.build(std::move(tris));

    // 指定の角度から、対象（蝶だけ or 全体）が画面に収まる距離にカメラを置く
    const CamParams& cp = ICON ? ICON_CAM : FULL_CAM;
    const AABB& fb = (cp.frame_butterfly && butterfly_box.bmin.x < INF) ? butterfly_box : scene_box;
    Vec3 center = (fb.bmin + fb.bmax) * 0.5;
    Vec3 size = fb.bmax - fb.bmin;
    center.x += size.x * cp.shift_x;
    center.y += size.y * cp.shift_y;

    double fov = cp.fov_deg * PI / 180.0;
    double half_h = std::tan(fov * 0.5);
    double half_w = half_h * ((double)W / H);
    // 縦横それぞれ収まる距離のうち遠いほう ＋ 奥行きの半分（手前に出ている部分のぶん）
    double dist = std::max(size.x * 0.5 / half_w, size.y * 0.5 / half_h) * cp.margin + size.z * 0.5;

    double yaw = cp.yaw_deg * PI / 180.0, pitch = cp.pitch_deg * PI / 180.0;
    Vec3 view_dir(std::sin(yaw) * std::cos(pitch), std::sin(pitch), std::cos(yaw) * std::cos(pitch));
    Vec3 cam_pos = center + view_dir * dist;
    Vec3 forward = (center - cam_pos).normalize();
    Vec3 right = forward.cross(Vec3(0, 1, 0)).normalize();
    Vec3 up = right.cross(forward).normalize();
    // 画面内の傾き（forward 軸まわりに right/up を回す）
    double roll = cp.roll_deg * PI / 180.0;
    Vec3 r2 = right * std::cos(roll) + up * std::sin(roll);
    Vec3 u2 = up * std::cos(roll) - right * std::sin(roll);
    right = r2; up = u2;

    std::vector<unsigned char> img((size_t)W * H * 3);

    std::cout << "Rendering " << W << "x" << H << " (" << SPP << " spp) with "
              << omp_get_max_threads() << " threads..." << std::endl;

    #pragma omp parallel for schedule(dynamic, 1)
    for (int y = 0; y < H; ++y) {
        RNG rng(1337 + (uint64_t)y * 9973);
        for (int x = 0; x < W; ++x) {
            Vec3 col(0);
            int hits = 0;   // カメラから直接モデルに当たったサンプル数（背景との境界のアンチエイリアス用）
            for (int s = 0; s < SPP; ++s) {
                double u = ((x + rng.next()) / W * 2.0 - 1.0) * half_w;
                double v = ((1.0 - (y + rng.next()) / H) * 2.0 - 1.0) * half_h;
                Vec3 dir = (forward + right * u + up * v).normalize();
                if (ICON) {
                    HitRecord probe;
                    if (!bvh.hit({cam_pos, dir}, probe)) continue;  // 背景は後で単色で塗る
                    ++hits;
                }
                Vec3 c = trace({cam_pos, dir}, bvh, mats, rng, 10);
                // ホタル（極端に明るい点）を抑える
                double m = std::max({c.x, c.y, c.z});
                if (m > 20.0) c = c * (20.0 / m);
                col = col + c;
            }
            int n = ICON ? std::max(hits, 1) : SPP;
            col = col / (double)n * EXPOSURE;

            // 彩度補正
            double lum = 0.2126 * col.x + 0.7152 * col.y + 0.0722 * col.z;
            col = Vec3(lum) + (col - Vec3(lum)) * SATURATION;
            col = {std::max(0.0, col.x), std::max(0.0, col.y), std::max(0.0, col.z)};

            // ACES トーンマッピング + ガンマ補正 (2.2)
            auto tonemap = [](double c) { return std::pow(aces(c), 1.0 / 2.2); };
            size_t idx = ((size_t)y * W + x) * 3;
            Vec3 out(tonemap(col.x), tonemap(col.y), tonemap(col.z));
            if (ICON) {
                // 背景色は補正をかけずそのまま出す。モデルとの境界は当たった割合で混ぜる
                double a = (double)hits / SPP;
                Vec3 bg(ICON_BG[0] / 255.0, ICON_BG[1] / 255.0, ICON_BG[2] / 255.0);
                out = out * a + bg * (1.0 - a);
            }
            img[idx + 0] = (unsigned char)(std::clamp(out.x, 0.0, 1.0) * 255.99);
            img[idx + 1] = (unsigned char)(std::clamp(out.y, 0.0, 1.0) * 255.99);
            img[idx + 2] = (unsigned char)(std::clamp(out.z, 0.0, 1.0) * 255.99);
        }
    }

    // ---- 輪郭線（イラスト風）：オブジェクトが変わる所と、奥行きが大きく飛ぶ所に、手前側に線を引く ----
    if (OUTLINE) {
        std::vector<int> ids((size_t)W * H, -1);
        std::vector<double> depth((size_t)W * H, INF);
        #pragma omp parallel for schedule(dynamic, 4)
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                double u = ((x + 0.5) / W * 2.0 - 1.0) * half_w;
                double v = ((1.0 - (y + 0.5) / H) * 2.0 - 1.0) * half_h;
                Vec3 dir = (forward + right * u + up * v).normalize();
                HitRecord rec;
                if (bvh.hit({cam_pos, dir}, rec)) {
                    ids[(size_t)y * W + x] = rec.obj;
                    depth[(size_t)y * W + x] = rec.t;
                }
            }
        }
        int rad = std::max(1, (int)std::lround(W * OUTLINE_WIDTH));
        std::vector<float> line((size_t)W * H, 0.0f);
        #pragma omp parallel for schedule(dynamic, 4)
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                size_t i = (size_t)y * W + x;
                int id0 = ids[i];
                if (id0 < 0) continue;                 // 背景には線を引かない
                double d0 = depth[i];
                bool edge = false;
                for (int dy = -rad; dy <= rad && !edge; ++dy) {
                    for (int dx = -rad; dx <= rad && !edge; ++dx) {
                        if (dx * dx + dy * dy > rad * rad) continue;
                        int xx = x + dx, yy = y + dy;
                        if (xx < 0 || yy < 0 || xx >= W || yy >= H) continue;
                        size_t j = (size_t)yy * W + xx;
                        bool farther = depth[j] > d0;    // 隣が奥（または背景）なら、こちらが手前
                        if (ids[j] != id0 && farther) edge = true;
                        else if (ids[j] == id0 && depth[j] - d0 > OUTLINE_DEPTH * d0) edge = true;
                    }
                }
                line[i] = edge ? 1.0f : 0.0f;
            }
        }
        // 線のふちを少しぼかしてから重ねる（ギザギザ防止）
        Vec3 lc(OUTLINE_RGB[0] / 255.0, OUTLINE_RGB[1] / 255.0, OUTLINE_RGB[2] / 255.0);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                double a = 0, wsum = 0;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        int xx = std::clamp(x + dx, 0, W - 1), yy = std::clamp(y + dy, 0, H - 1);
                        double w = (dx == 0 && dy == 0) ? 4.0 : (dx == 0 || dy == 0 ? 2.0 : 1.0);
                        a += line[(size_t)yy * W + xx] * w;
                        wsum += w;
                    }
                a /= wsum;
                if (a <= 0) continue;
                size_t idx = ((size_t)y * W + x) * 3;
                for (int c = 0; c < 3; ++c) {
                    double base = img[idx + c] / 255.0;
                    img[idx + c] = (unsigned char)(std::clamp(base * (1 - a) + lc[c] * a, 0.0, 1.0) * 255.99);
                }
            }
        }
    }

    // 出力ファイル名：実行日時-murasame.png（例: 2026-12-03-142130-murasame.png）
    // アイコンモードは 2026-12-03-142130-murasame-icon.png
    std::time_t now = std::time(nullptr);
    char stamp[32];
    std::strftime(stamp, sizeof(stamp), "%Y-%m-%d-%H%M%S", std::localtime(&now));
    std::string out_name = std::string(stamp) + (ICON ? "-murasame-icon.png" : "-murasame.png");
    stbi_write_png(out_name.c_str(), W, H, 3, img.data(), W * 3);
    std::cout << "Saved " << out_name << "!" << std::endl;
    return 0;
}