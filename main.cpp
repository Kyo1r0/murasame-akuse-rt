#define TINYOBJLOADER_IMPLEMENTATION
#include "tiny_obj_loader.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>
#include <omp.h>
#include <unistd.h>   // isatty（進捗表示を端末とログで出し分ける）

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

struct GGXEnergy;   // 下で定義（金属のマルチスキャッタリング補正の表）

struct Material {
    Vec3 color{0.8};
    double metallic = 0.0;
    double roughness = 0.4;
    double transmission = 0.0;
    double ior = 1.5;
    double clearcoat = 0.5;   // 表面のツヤ（エナメル感）の強さ
    // 透過物の吸収（Beer–Lambert）。中を absorb_dist だけ進むと色がちょうど color になる
    //   0 なら従来どおり「入るときに color を1回掛ける」
    double absorb_dist = 0.0;
    // 分散（波長で屈折率が変わる）の強さ = アッベ数。0 なら分散なし。小さいほど虹色が強い
    double abbe = 0.0;
    // 金属の複素屈折率 η + i·k（RGB の3波長ぶん）。k が全部 0 なら従来の Schlick（F0 = color）
    Vec3 eta{0.0}, k{0.0};
    // 粗い金属のマルチスキャッタリング補正用（金属だけ。GGXEnergy は下で定義）
    std::shared_ptr<const GGXEnergy> ms;
    Vec3 ms_F0{0.0};          // 正面の反射率（失われた光をこの色で足し戻す）
    bool ms_ready = false;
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
//   構築: SAH（Surface Area Heuristic）をビン分割で近似して、分割位置を「レイが当たりそうな確率 × 中身の数」で選ぶ
//   走査: 再帰ではなくスタックで回し、近い子から先に調べる（遠い子は今の最短距離より奥なら丸ごと飛ばせる）
//   参考: PBRT v4 7.3「Bounding Volume Hierarchies」, Wald "On fast Construction of SAH-based BVHs" (2007)
// 走査コストの計測用（--heatmap）。何個の箱と三角形を調べたか
struct TraversalStats {
    int nodes = 0;   // 取り出して箱の判定をしたノード数
    int tris = 0;    // 交差判定をした三角形の数
};

struct BVHNode {
    AABB box;
    int left = -1, right = -1;
    int start = 0, count = 0;
    int axis = 0;            // 分割した軸（走査で近い子を先に選ぶのに使う）
};

// 逆数を先に計算しておくスラブ判定（ノードごとの割り算をなくす）
inline bool hit_box(const AABB& b, const Vec3& o, const Vec3& inv, double t_min, double t_max) {
    for (int a = 0; a < 3; ++a) {
        double t0 = (b.bmin[a] - o[a]) * inv[a];
        double t1 = (b.bmax[a] - o[a]) * inv[a];
        if (inv[a] < 0.0) std::swap(t0, t1);
        t_min = t0 > t_min ? t0 : t_min;
        t_max = t1 < t_max ? t1 : t_max;
        if (t_max < t_min) return false;
    }
    return true;
}

inline double surface_area(const AABB& b) {
    Vec3 e = b.bmax - b.bmin;
    if (e.x < 0) return 0.0;
    return 2.0 * (e.x * e.y + e.y * e.z + e.z * e.x);
}

class BVH {
public:
    std::vector<Triangle> tris;
    std::vector<BVHNode> nodes;
    int max_depth = 0;

    void build(std::vector<Triangle>&& input_tris) {
        tris = std::move(input_tris);
        nodes.reserve(tris.size() * 2);
        build_recursive(0, (int)tris.size(), 1);
    }

    // 一番手前の交差を探す
    bool hit(const Ray& r, HitRecord& rec) const { return traverse<false>(r, rec, false, nullptr); }
    // 何かに当たるかだけ知りたい（影の判定）。最初に見つかった時点で終わる
    bool occluded(const Ray& r) const { HitRecord tmp; return traverse<false>(r, tmp, true, nullptr); }
    // hit と同じだが、調べたノード数・三角形数を数える（ヒートマップ用。通常の描画では使わない）
    bool hit_counted(const Ray& r, HitRecord& rec, TraversalStats& st) const { return traverse<true>(r, rec, false, &st); }

private:
    static constexpr int SAH_BINS = 16;
    static constexpr int MAX_LEAF = 4;
public:
    static constexpr int STACK_SIZE = 128;
private:
    static constexpr double COST_TRAVERSE = 1.0;   // ノード1つ調べるコスト（三角形1つを 1 とした相対値）

    int build_recursive(int start, int end, int depth) {
        max_depth = std::max(max_depth, depth);
        int node_idx = (int)nodes.size();
        nodes.emplace_back();
        AABB box, cbox;   // cbox = 重心の範囲（ビンの割り当てに使う）
        for (int i = start; i < end; ++i) {
            box.expand(tris[i].v0);
            box.expand(tris[i].v1);
            box.expand(tris[i].v2);
            cbox.expand(tris[i].centroid());
        }
        nodes[node_idx].box = box;
        int count = end - start;
        auto make_leaf = [&]() {
            nodes[node_idx].start = start;
            nodes[node_idx].count = count;
            return node_idx;
        };
        if (count <= 2) return make_leaf();

        // 各軸を SAH_BINS 個のビンに分け、ビンの境目ごとに SAH コストを評価する
        int best_axis = -1, best_split = -1;
        double best_cost = INF;
        for (int axis = 0; axis < 3; ++axis) {
            double lo = cbox.bmin[axis], hi = cbox.bmax[axis];
            if (hi - lo < 1e-12) continue;
            AABB bin_box[SAH_BINS];
            int bin_cnt[SAH_BINS] = {0};
            double scale = SAH_BINS / (hi - lo);
            for (int i = start; i < end; ++i) {
                int b = std::min(SAH_BINS - 1, (int)((tris[i].centroid()[axis] - lo) * scale));
                bin_cnt[b]++;
                bin_box[b].expand(tris[i].v0);
                bin_box[b].expand(tris[i].v1);
                bin_box[b].expand(tris[i].v2);
            }
            // 左から・右から累積して、境目 k（ビン 0..k が左）ごとの面積×個数を求める
            double left_area[SAH_BINS], right_area[SAH_BINS];
            int left_cnt[SAH_BINS], right_cnt[SAH_BINS];
            AABB acc; int n = 0;
            for (int k = 0; k < SAH_BINS - 1; ++k) {
                if (bin_cnt[k]) acc.expand(bin_box[k]);
                n += bin_cnt[k];
                left_area[k] = surface_area(acc); left_cnt[k] = n;
            }
            acc = AABB(); n = 0;
            for (int k = SAH_BINS - 1; k > 0; --k) {
                if (bin_cnt[k]) acc.expand(bin_box[k]);
                n += bin_cnt[k];
                right_area[k - 1] = surface_area(acc); right_cnt[k - 1] = n;
            }
            for (int k = 0; k < SAH_BINS - 1; ++k) {
                if (left_cnt[k] == 0 || right_cnt[k] == 0) continue;
                double cost = left_area[k] * left_cnt[k] + right_area[k] * right_cnt[k];
                if (cost < best_cost) { best_cost = cost; best_axis = axis; best_split = k; }
            }
        }

        double parent_area = surface_area(box);
        double split_cost = COST_TRAVERSE + (parent_area > 0 ? best_cost / parent_area : INF);
        // 分けても得しない（かつ十分少ない）なら葉にする
        if (count <= MAX_LEAF && (best_axis < 0 || split_cost >= count)) return make_leaf();

        int mid;
        int axis;
        if (best_axis >= 0) {
            axis = best_axis;
            double lo = cbox.bmin[axis];
            double scale = SAH_BINS / (cbox.bmax[axis] - lo);
            auto it = std::partition(tris.begin() + start, tris.begin() + end,
                [&](const Triangle& t) {
                    int b = std::min(SAH_BINS - 1, (int)((t.centroid()[axis] - lo) * scale));
                    return b <= best_split;
                });
            mid = (int)(it - tris.begin());
        } else {
            // 重心がすべて同じ点（縮退）→ 個数で半分に割る
            Vec3 extent = box.bmax - box.bmin;
            axis = (extent.x > extent.y && extent.x > extent.z) ? 0 : (extent.y > extent.z ? 1 : 2);
            mid = (start + end) / 2;
        }
        nodes[node_idx].axis = axis;
        int l = build_recursive(start, mid, depth + 1);
        int r = build_recursive(mid, end, depth + 1);
        nodes[node_idx].left = l;
        nodes[node_idx].right = r;
        return node_idx;
    }

    // COUNT はコンパイル時の定数なので、通常の描画（COUNT=false）では数える処理ごと消える
    template <bool COUNT>
    bool traverse(const Ray& r, HitRecord& rec, bool any_hit, TraversalStats* st) const {
        Vec3 inv(1.0 / r.d.x, 1.0 / r.d.y, 1.0 / r.d.z);
        bool dir_neg[3] = {inv.x < 0, inv.y < 0, inv.z < 0};
        // 子は「左 = 分割軸で小さい側」。レイが負の向きなら右（大きい側）が近い
        int stack[STACK_SIZE];   // 積まれるのは最大で「木の深さ」個
        int sp = 0;
        stack[sp++] = 0;
        bool found = false;
        while (sp > 0) {
            const BVHNode& node = nodes[stack[--sp]];
            if constexpr (COUNT) st->nodes++;
            if (!hit_box(node.box, r.o, inv, 1e-6, rec.t)) continue;
            if (node.count > 0) {
                if constexpr (COUNT) st->tris += node.count;
                for (int i = 0; i < node.count; ++i) {
                    if (intersect_triangle(r, tris[node.start + i], rec.t, rec)) {
                        found = true;
                        if (any_hit) return true;
                    }
                }
                continue;
            }
            // 近い子を後に積む → 先に取り出される
            if (dir_neg[node.axis]) {
                stack[sp++] = node.left;
                stack[sp++] = node.right;
            } else {
                stack[sp++] = node.right;
                stack[sp++] = node.left;
            }
        }
        return found;
    }
};

// 乱数ユーティリティ：PCG32（O'Neill 2014, https://www.pcg-random.org/）
//   状態 64bit・出力 32bit の小さな乱数。mt19937_64（状態 2.5KB）より軽く、統計的な質も十分
//   PBRT v4 も同じ PCG32 を使い、ピクセルごとに「系列（stream）」を変えている（PBRT v4 B.2.11）
inline uint64_t splitmix64(uint64_t z) {   // 整数を「よく混ぜる」ハッシュ（ピクセル座標 → シード）
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
struct RNG {
    uint64_t state = 0, inc = 1;
    // seed: 開始位置、seq: 系列番号（違う系列どうしは重ならない）
    explicit RNG(uint64_t seed, uint64_t seq = 0x14057b7ef767814fULL) {
        inc = (seq << 1u) | 1u;
        next_u32();
        state += seed;
        next_u32();
    }
    // ピクセル (x, y) 専用の乱数。並列化の分け方（行・タイル）やスレッド数を変えても同じ画像になる
    static RNG for_pixel(int x, int y, uint64_t salt = 1337) {
        uint64_t key = ((uint64_t)(uint32_t)y << 32) | (uint32_t)x;
        return RNG(splitmix64(key ^ salt), splitmix64(key + salt));
    }
    uint32_t next_u32() {
        uint64_t old = state;
        state = old * 6364136223846793005ULL + inc;
        uint32_t xorshifted = (uint32_t)(((old >> 18u) ^ old) >> 27u);
        uint32_t rot = (uint32_t)(old >> 59u);
        return (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
    }
    double next() { return next_u32() * 0x1p-32; }   // [0, 1)
    Vec3 in_unit_sphere() {
        while (true) {
            Vec3 p(next() * 2 - 1, next() * 2 - 1, next() * 2 - 1);
            if (p.dot(p) < 1.0) return p;
        }
    }
};

// ===== ピクセルフィルタ（-DMURASAME_PIXEL_FILTER=0/1/2/3 で切り替え）=====
//   0 = Box（ピクセルの中で一様。従来どおり）【既定】
//   1 = Tent（三角形、半径 1 px）
//   2 = Gaussian（半径 1.5 px、σ = 0.5 px。PBRT v4 の既定のフィルタ）
//   3 = Blackman-Harris（半径 1.5 px。Cycles の既定と同じ形の窓関数）
// 重みを掛けて周りのピクセルに足し込む（splat）代わりに、フィルタの形どおりにサンプル位置をばらまく
// 「フィルタ重点サンプリング」（PBRT v4 8.8.3 の FilterSampler）。フィルタが正の値だけなら重みはいつも 1 なので、
// 今までどおり「そのピクセルのサンプルの平均」で済み、ピクセルごとに独立したまま（タイル並列・ピクセルごとの乱数と相性が良い）
#ifndef MURASAME_PIXEL_FILTER
#define MURASAME_PIXEL_FILTER 0
#endif
constexpr int PIXEL_FILTER = MURASAME_PIXEL_FILTER;
static_assert(PIXEL_FILTER >= 0 && PIXEL_FILTER <= 3, "MURASAME_PIXEL_FILTER は 0〜3");

// 1次元のフィルタの形 f(t)（t はピクセル中心からのずれ、px）。2次元は f(x)·f(y) の積（分離可能）
constexpr double FILTER_RADIUS = PIXEL_FILTER == 1 ? 1.0 : PIXEL_FILTER >= 2 ? 1.5 : 0.5;
double filter_1d(double t) {
    const double r = FILTER_RADIUS;
    if (std::abs(t) >= r) return 0.0;
    switch (PIXEL_FILTER) {
    case 1: return 1.0 - std::abs(t);
    case 2: {   // PBRT v4 の Gaussian: 半径の所で 0 になるよう、端の値を引く
        const double s = 0.5;
        auto g = [s](double x) { return std::exp(-x * x / (2 * s * s)); };
        return std::max(0.0, g(t) - g(r));
    }
    case 3: {   // Blackman-Harris（4項）。幅 2r の窓
        const double u = (t + r) / (2 * r);
        return 0.35875 - 0.48829 * std::cos(2 * PI * u) + 0.14128 * std::cos(4 * PI * u)
             - 0.01168 * std::cos(6 * PI * u);
    }
    default: return 1.0;
    }
}

// f(t) の形どおりに t を引くための表（累積分布 CDF を細かく区切って逆引きする）
struct FilterTable {
    static constexpr int N = 1024;
    double cdf[N + 1];
    FilterTable() {
        const double r = FILTER_RADIUS, dt = 2 * r / N;
        cdf[0] = 0;
        for (int i = 0; i < N; ++i) {   // 台形公式で積分
            double a = -r + i * dt, b = a + dt;
            cdf[i + 1] = cdf[i] + 0.5 * (filter_1d(a) + filter_1d(b)) * dt;
        }
        for (int i = 1; i <= N; ++i) cdf[i] /= cdf[N];
    }
    // u ∈ [0,1) → t ∈ [-r, r)。区間の中は直線で補間（f を区分線形とみなした逆関数の近似）
    double sample(double u) const {
        int lo = int(std::upper_bound(cdf, cdf + N + 1, u) - cdf) - 1;
        lo = std::clamp(lo, 0, N - 1);
        double w = cdf[lo + 1] - cdf[lo];
        double f = w > 0 ? (u - cdf[lo]) / w : 0.5;
        return -FILTER_RADIUS + (lo + f) * (2 * FILTER_RADIUS / N);
    }
};

// ピクセルの左上を 0 とした、サンプル位置のずれ（px）。乱数はどのフィルタでも1軸につき1個だけ使う
double pixel_jitter(RNG& rng) {
    double u = rng.next();
    if constexpr (PIXEL_FILTER == 0) return u;                       // 従来どおり（出力も完全一致）
    if constexpr (PIXEL_FILTER == 1)                                 // 三角形は逆関数が式で書ける
        return 0.5 + (u < 0.5 ? std::sqrt(2 * u) - 1 : 1 - std::sqrt(2 - 2 * u));
    static const FilterTable table;
    return 0.5 + table.sample(u);
}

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

// 誘電体（ガラス・宝石）の正確なフレネル反射率。eta = 進む先の屈折率 / 今いる側の屈折率
//   cos_i は境界の法線と入射側の向きの余弦（> 0）。全反射なら 1
//   参考: PBRT v4 9.3.1「The Fresnel Equations」(FrDielectric)
double fresnel_dielectric(double cos_i, double eta) {
    cos_i = std::clamp(cos_i, -1.0, 1.0);
    if (cos_i < 0.0) { eta = 1.0 / eta; cos_i = -cos_i; }
    double sin2_t = (1.0 - cos_i * cos_i) / (eta * eta);
    if (sin2_t >= 1.0) return 1.0;
    double cos_t = std::sqrt(1.0 - sin2_t);
    double r_parl = (eta * cos_i - cos_t) / (eta * cos_i + cos_t);
    double r_perp = (cos_i - eta * cos_t) / (cos_i + eta * cos_t);
    return (r_parl * r_parl + r_perp * r_perp) * 0.5;
}

// ===== 導体（金属）のフレネル =====
//   金属は屈折率が複素数 η + i·k（k = 消衰係数：中に入った光がすぐ吸われる強さ）。
//   誘電体と同じフレネルの式に複素数を入れると、金属の「正面の色」と「斜めでの色の変わり方」が出る。
//   参考: PBRT v4 9.3.6「The Fresnel Equations for Conductors」(FrComplex)
double fresnel_conductor(double cos_i, double eta, double k) {
    using C = std::complex<double>;
    cos_i = std::clamp(cos_i, 0.0, 1.0);
    C e(eta, k);
    double sin2_i = 1.0 - cos_i * cos_i;
    C sin2_t = sin2_i / (e * e);
    C cos_t = std::sqrt(1.0 - sin2_t);
    C r_parl = (e * cos_i - cos_t) / (e * cos_i + cos_t);
    C r_perp = (cos_i - e * cos_t) / (cos_i + e * cos_t);
    return (std::norm(r_parl) + std::norm(r_perp)) * 0.5;
}
Vec3 fresnel_conductor(double cos_i, const Vec3& eta, const Vec3& k) {
    return {fresnel_conductor(cos_i, eta.x, k.x), fresnel_conductor(cos_i, eta.y, k.y),
            fresnel_conductor(cos_i, eta.z, k.z)};
}
// 「正面の色 r」と「縁の色味 g」から η, k を作る（Gulbrandsen 2014, "Artist Friendly Metallic Fresnel", JCGT）
//   r = 真正面から見たときの反射率（= 今までの金の color）、g = 斜めから見たときの色の残り方（1 で縁まで r に近い）
//   正面の色を変えずに、物理的な斜めの変化だけを入れられる
void artist_to_conductor(double r, double g, double& eta, double& k) {
    r = std::clamp(r, 0.0, 0.999);   // r = 1 だと η の式が割り算 0 になる
    double sr = std::sqrt(r);
    double n_min = (1.0 - r) / (1.0 + r);       // k が最大になる側
    double n_max = (1.0 + sr) / (1.0 - sr);     // k = 0（誘電体）側
    eta = g * n_min + (1.0 - g) * n_max;
    double k2 = (r * (eta + 1.0) * (eta + 1.0) - (eta - 1.0) * (eta - 1.0)) / (1.0 - r);
    k = std::sqrt(std::max(0.0, k2));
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
// 宝石の中をこの距離進むと指定の色になる（0 で従来の「入るときに1回だけ色を掛ける」近似）
//   宝石の中を光が進む距離を実際に測ると、平均 0.06（中央値 0.04〜0.06、上位 1% で 0.2）だったので、
//   「平均的な道のりでちょうど指定のピンク」になる 0.06 にした（2026-12-20）。
//   小さくするほど濃く・赤寄りになる（緑が先に吸われるので、長い道のりほど赤が残る）
//   ※以前の 1.2 は、宝石のメッシュが裏返しだったせいで「カメラからの距離（約 6.5）」で吸収していた頃の値
constexpr double GEM_ABSORB_DIST = 0.06;
constexpr double CLEARCOAT_IOR   = 1.5;
// 宝石の分散（虹色のきらめき）。make DISPERSION=1（-DMURASAME_DISPERSION=1）で有効【既定はオフ】
//   光線ごとに R/G/B のどれか1色だけを運び（重み 3 倍）、その色の波長での屈折率で曲げる
//   屈折率は Cauchy の式 n(λ) = A + B/λ²。B はアッベ数 V = (n_d − 1)/(n_F − n_C) から決める
//   色ごとにばらばらな向きへ曲がるぶん色のノイズが増えるので、SPP を多めに
#ifndef MURASAME_DISPERSION
#define MURASAME_DISPERSION 0
#endif
constexpr bool   DISPERSION = MURASAME_DISPERSION != 0;
#ifndef MURASAME_GEM_ABBE
#define MURASAME_GEM_ABBE 30.0
#endif
constexpr double GEM_ABBE = MURASAME_GEM_ABBE;   // 参考: ダイヤモンド 55、鉛ガラス 30 前後、ルチル 10 未満
constexpr double WAVELENGTH_NM[3] = {650.0, 550.0, 450.0};   // R, G, B の代表波長
// 中心（550nm）での屈折率 n とアッベ数 V から、波長 λ での屈折率（Cauchy の式）
inline double cauchy_ior(double n, double abbe, double lambda_nm) {
    if (abbe <= 0.0) return n;
    const double F = 486.1, C = 656.3;   // フラウンホーファー線（F 線: 青、C 線: 赤）
    double B = (n - 1.0) / abbe / (1.0 / (F * F) - 1.0 / (C * C));
    return n + B * (1.0 / (lambda_nm * lambda_nm) - 1.0 / (550.0 * 550.0));
}   // クリアコート（塗膜）の屈折率。正面の反射率は約 4%
// 金のフレネルの計算方法（-DMURASAME_METAL_FRESNEL=0/1/2 で切り替え）
//   0 = 従来の Schlick 近似（F0 = 金の color、斜めほど白に近づく）
//   1 = 導体フレネル。正面の色は color のまま、縁の色味は実測の金から求めた値（Gulbrandsen 2014）【既定】
//   2 = 導体フレネル。実測の金の η, k をそのまま使う（正面の色も実測値 ≒ (0.97, 0.80, 0.32) になる）
#ifndef MURASAME_METAL_FRESNEL
#define MURASAME_METAL_FRESNEL 1
#endif
constexpr int METAL_FRESNEL = MURASAME_METAL_FRESNEL;
// 金の複素屈折率（R≈650nm, G≈550nm, B≈450nm 付近の代表値。Mitsuba などの RGB 用の値と同じ）
const Vec3 GOLD_ETA(0.143, 0.374, 1.442);
const Vec3 GOLD_K  (3.983, 2.385, 1.603);
// 上の実測値を Gulbrandsen の (r, g) に直したときの g（縁の色味）。青だけ 0.70 → 斜めで青が戻ってくる量が控えめ
const Vec3 GOLD_EDGE_TINT(0.999, 0.985, 0.703);
// ===== イラスト風の見た目 =====
// make ILLUST=0（または -DMURASAME_ILLUST=0）で写実寄りの計算に切り替えられる
#ifndef MURASAME_ILLUST
#define MURASAME_ILLUST 1
#endif
constexpr bool   ILLUST        = MURASAME_ILLUST != 0;   // false で従来の写実寄りの計算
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
// 輪郭線
constexpr bool   OUTLINE        = true;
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
Vec3 sample_environment(const Vec3& dir, bool with_lights = true) {
    Vec3 d = dir.normalize();
    // 右上からの強いキーライト（金のビーズと蝶のベベルにハイライトを作る）
    double key = with_lights ? std::pow(std::max(0.0, d.dot(KEY_DIR)), 24.0) * ENV_KEY : 0.0;
    // 左側からの柔らかいリムライト
    double rim = with_lights ? std::pow(std::max(0.0, d.dot(RIM_DIR)), 8.0) * ENV_RIM : 0.0;
    // 全体の優しいグラデーション背景（色を濁らせないよう、ほぼ無彩色に）
    double t = 0.5 * (d.y + 1.0);
    Vec3 sky = Vec3(0.96, 0.95, 0.98) * t + Vec3(0.70, 0.68, 0.74) * (1.0 - t);
    return sky * ENV_SKY + Vec3(1.0, 0.96, 0.90) * key + Vec3(0.85, 0.90, 1.0) * rim;
}

// モンテカルロ・パストレーシング本体
double smoothstep(double e0, double e1, double x) {
    double t = std::clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// ===== GGX マイクロファセット（金属の反射） =====
//   表面を「向きがばらばらな小さな鏡の集まり」と考え、その向きの分布を GGX（Trowbridge–Reitz）で表す
//   サンプリングは「見えている微小面の法線の分布」（VNDF, Heitz 2018）から引く → 重みが G2/G1 だけになり、ばらつきが小さい
//   参考: PBRT v4 9.6「Roughness Using Microfacet Theory」, Heitz "Sampling the GGX Distribution of Visible Normals" (JCGT 2018)

// n を z 軸とする正規直交基底（Duff et al. "Building an Orthonormal Basis, Revisited" 2017）
inline void onb(const Vec3& n, Vec3& t, Vec3& b) {
    double sign = std::copysign(1.0, n.z);
    double a = -1.0 / (sign + n.z);
    double c = n.x * n.y * a;
    t = Vec3(1.0 + sign * n.x * n.x * a, sign * c, -sign * n.x);
    b = Vec3(c, sign + n.y * n.y * a, -n.y);
}

// Smith の Λ（局所座標、z が法線）。G1 = 1 / (1 + Λ)
inline double smith_lambda(const Vec3& w, double alpha) {
    double cos2 = w.z * w.z;
    if (cos2 <= 0.0) return INF;
    double tan2 = std::max(0.0, 1.0 - cos2) / cos2;
    return 0.5 * (-1.0 + std::sqrt(1.0 + alpha * alpha * tan2));
}

// 視線 wo（局所座標、上向き）から見える微小面の法線を1つ引く（等方 GGX、Heitz 2018 のアルゴリズム）
Vec3 sample_ggx_vndf(const Vec3& wo, double alpha, double u1, double u2) {
    Vec3 vh = Vec3(alpha * wo.x, alpha * wo.y, wo.z).normalize();   // 粗さ1の半球に引き伸ばす
    double lensq = vh.x * vh.x + vh.y * vh.y;
    Vec3 t1 = lensq > 0 ? Vec3(-vh.y, vh.x, 0) / std::sqrt(lensq) : Vec3(1, 0, 0);
    Vec3 t2 = vh.cross(t1);
    double r = std::sqrt(u1), phi = 2.0 * PI * u2;
    double p1 = r * std::cos(phi), p2 = r * std::sin(phi);
    double s = 0.5 * (1.0 + vh.z);
    p2 = (1.0 - s) * std::sqrt(std::max(0.0, 1.0 - p1 * p1)) + s * p2;   // 見えている側に寄せる
    Vec3 nh = t1 * p1 + t2 * p2 + vh * std::sqrt(std::max(0.0, 1.0 - p1 * p1 - p2 * p2));
    return Vec3(alpha * nh.x, alpha * nh.y, std::max(1e-6, nh.z)).normalize();   // 元の粗さに戻す
}

// ===== 粗い金属のマルチスキャッタリング補正（Kulla & Conty 2017 / Turquin 2019） =====
//   GGX（Smith のモデル）は「微小面で1回だけ反射した光」しか数えない。粗い面では、微小面に当たって
//   反射した光が隣の微小面に遮られて捨てられる（上の `wi_l.z <= 0` と G2/G1 < 1 の所）が、
//   実際にはその光は何度か跳ね返ってから外に出てくる。だから粗い金属ほど実物より暗くなる。
//   E(μ) = 「F = 1 の真っ白な金属を余弦 μ の向きから見たとき、1回散乱で返ってくる光の割合」を
//   前もってモンテカルロで表にしておき、失われた 1 − E を F0 の色で足し戻す：
//     重み × (1 + F0 · (1 − E(μ)) / E(μ))      （Turquin 2019 の近似）
//   参考: PBRT v4 では扱わない（Mitsuba 3 / Filament が採用）。Kulla & Conty "Revisiting Physically Based
//         Shading at Imageworks" (SIGGRAPH 2017 Course), Turquin "Practical multiple scattering compensation
//         for microfacet models" (2019)
#ifndef MURASAME_METAL_MS
#define MURASAME_METAL_MS 1
#endif
constexpr bool METAL_MS = MURASAME_METAL_MS != 0;
struct GGXEnergy {
    static constexpr int N = 32;   // μ の刻み数
    double E[N] = {0};
    // 1回散乱のエネルギー E(μ) を、描画と同じサンプリング（VNDF + 重み G2/G1）で見積もる
    static double estimate(double mu, double alpha, RNG& rng, int samples) {
        Vec3 wo(std::sqrt(std::max(0.0, 1.0 - mu * mu)), 0.0, mu);
        double sum = 0.0;
        for (int s = 0; s < samples; ++s) {
            double u1 = rng.next(), u2 = rng.next();
            Vec3 m = sample_ggx_vndf(wo, alpha, u1, u2);
            Vec3 wi = wo * -1.0 + m * (2.0 * wo.dot(m));   // reflect(-wo, m)
            if (wi.z <= 0.0) continue;
            double lo = smith_lambda(wo, alpha), li = smith_lambda(wi, alpha);
            sum += (1.0 + lo) / (1.0 + lo + li);
        }
        return sum / samples;
    }
    void build(double alpha, int samples = 4096) {
        RNG rng(20171231);   // 固定のシード → 毎回同じ表（画像も毎回同じ）
        for (int i = 0; i < N; ++i) E[i] = estimate((i + 0.5) / N, alpha, rng, samples);
    }
    double eval(double mu) const {
        double x = std::clamp(mu * N - 0.5, 0.0, N - 1.0);
        int i = std::min(N - 2, (int)x);
        double f = x - i;
        return E[i] * (1.0 - f) + E[i + 1] * f;
    }
};

// 光源の方向に何もなければ true（影の判定）
bool visible(const BVH& bvh, const Vec3& p, const Vec3& dir) {
    return !bvh.occluded({p, dir});
}

// first_hit: カメラからの1本目の交差を呼び出し側ですでに求めてあるなら渡す（BVH を二重に走査しない）
//            nullptr なら1本目もここで調べる
Vec3 trace(Ray r, const BVH& bvh, const std::vector<Material>& mats, RNG& rng, int max_depth,
           const HitRecord* first_hit = nullptr) {
    Vec3 throughput(1.0);
    Vec3 radiance(0.0);
    bool specular_path = true;   // カメラから直接 or 鏡面反射で来た光線か
    int wl = -1;                 // 分散: この光線が運んでいる色（-1 = まだ全色、0/1/2 = R/G/B だけ）

    for (int depth = 0; depth < max_depth; ++depth) {
        HitRecord rec;
        bool hit;
        if (depth == 0 && first_hit) { rec = *first_hit; hit = true; }
        else hit = bvh.hit(r, rec);
        if (!hit) {
            // 拡散反射のあとはライトを直接計算済みなので、空だけを足す（粒の原因だった二重カウントを防ぐ）
            radiance = radiance + throughput * sample_environment(r.d, specular_path);
            break;
        }

        const Material& mat = mats[rec.mat_id];
        Vec3 unit_d = r.d.normalize();
        bool front_face = unit_d.dot(rec.geo_normal) < 0;
        Vec3 n  = front_face ? rec.normal : -rec.normal;
        Vec3 gn = front_face ? rec.geo_normal : -rec.geo_normal;
        Vec3 p_off = rec.pos + gn * 1e-4;

        // 透過物の中を進んできた（裏から当たった）なら、進んだ距離ぶん吸収する（Beer–Lambert の法則）
        //   T = exp(-σ_a · d)、σ_a = -ln(color) / absorb_dist
        //   → 薄い縁は淡く、厚い所・中で何度も反射した光は濃く色づく（宝石らしい色の深さ）
        if (mat.transmission > 0.0 && mat.absorb_dist > 0.0 && !front_face) {
            double d = rec.t * r.d.length() / mat.absorb_dist;
            auto tr = [d](double c) { return std::exp(std::log(std::max(c, 1e-6)) * d); };
            throughput = throughput * Vec3(tr(mat.color.x), tr(mat.color.y), tr(mat.color.z));
        }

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

        // 1. ガラス・宝石の屈折：GGX の粗い誘電体（Walter et al. 2007）
        //    金属と同じく「見えている微小面の法線 m」を VNDF で1つ引き、その m に対して
        //    正確な誘電体フレネル F(wo·m) の確率で反射、残りで屈折（スネル）する。
        //    重み = G2/G1(wo)（D と pdf は打ち消し合う）。roughness を上げるとすりガラスになる
        if (mat.transmission > 0.0 && rng.next() < mat.transmission) {
            double ior = mat.ior;
            if (DISPERSION && mat.abbe > 0.0) {
                // 初めて分散する物に当たったら、運ぶ色を1つ選ぶ（3色を均等に → 重み 3 で期待値は同じ）
                if (wl < 0) {
                    wl = std::min(2, (int)(rng.next() * 3.0));
                    throughput = throughput * Vec3(wl == 0 ? 3.0 : 0.0, wl == 1 ? 3.0 : 0.0, wl == 2 ? 3.0 : 0.0);
                }
                ior = cauchy_ior(mat.ior, mat.abbe, WAVELENGTH_NM[wl]);
            }
            double eta = front_face ? ior : 1.0 / ior;   // 進む先 / 今いる側 の屈折率の比
            double alpha = std::max(1e-3, mat.roughness * mat.roughness);
            Vec3 t, b;
            onb(n, t, b);
            Vec3 wo_l((-unit_d).dot(t), (-unit_d).dot(b), (-unit_d).dot(n));
            if (wo_l.z <= 0.0) wo_l.z = 1e-4;
            wo_l = wo_l.normalize();
            double u1 = rng.next(), u2 = rng.next();
            Vec3 m_l = sample_ggx_vndf(wo_l, alpha, u1, u2);
            double F = fresnel_dielectric(wo_l.dot(m_l), eta);
            Vec3 wi_l;
            bool reflected = false;
            if (rng.next() < F || !refract(-wo_l, m_l, 1.0 / eta, wi_l)) {
                wi_l = reflect(-wo_l, m_l);
                reflected = true;
                if (wi_l.z <= 0.0) break;          // 微小面で反射して表面の下へ → 遮られる
            } else if (wi_l.z >= 0.0) {
                break;                              // 屈折したのに表面の上へ出る → 遮られる
            }
            double lo = smith_lambda(wo_l, alpha);
            double li = smith_lambda(Vec3(wi_l.x, wi_l.y, std::abs(wi_l.z)), alpha);
            throughput = throughput * ((1.0 + lo) / (1.0 + lo + li));
            Vec3 next_dir = (t * wi_l.x + b * wi_l.y + n * wi_l.z).normalize();
            // absorb_dist が無いときの近似：色が付くのは中に入るときだけ（出るときにも掛けると濃く濁る）
            if (!reflected && front_face && mat.absorb_dist <= 0.0) throughput = throughput * mat.color;
            Vec3 offset = (next_dir.dot(gn) > 0 ? gn : -gn) * 1e-4;
            r = {rec.pos + offset, next_dir};
            specular_path = true;
        }
        // 2. 金属反射（金のビーズ鎖など）：GGX マイクロファセット + VNDF サンプリング
        else if (mat.metallic > rng.next()) {
            double alpha = std::max(1e-3, mat.roughness * mat.roughness);   // 見た目の粗さ → GGX の α（よく使う2乗の対応）
            Vec3 t, b;
            onb(n, t, b);
            Vec3 wo_l((-unit_d).dot(t), (-unit_d).dot(b), (-unit_d).dot(n));
            if (wo_l.z <= 0.0) wo_l.z = 1e-4;   // スムーズ法線の裏から見ている（輪郭付近）→ ほぼ真横として扱う
            wo_l = wo_l.normalize();
            Vec3 m_l = sample_ggx_vndf(wo_l, alpha, rng.next(), rng.next());
            Vec3 wi_l = reflect(-wo_l, m_l);
            if (wi_l.z <= 0.0) break;            // 微小面で反射して下向き → 表面に遮られる（エネルギーが少し減る）
            Vec3 next_dir = (t * wi_l.x + b * wi_l.y + n * wi_l.z).normalize();
            if (next_dir.dot(gn) <= 0) break;
            // 重み = F(wi·m) · G2 / G1(wo)（VNDF で引くと D と余弦と pdf が打ち消し合う）
            double lo = smith_lambda(wo_l, alpha), li = smith_lambda(wi_l, alpha);
            double g2_over_g1 = (1.0 + lo) / (1.0 + lo + li);
            double cos_h = std::clamp(wi_l.dot(m_l), 0.0, 1.0);   // 微小面に対する入射角の余弦
            Vec3 fresnel;
            if (mat.k.x + mat.k.y + mat.k.z > 0.0) {
                fresnel = fresnel_conductor(cos_h, mat.eta, mat.k);   // 複素屈折率の導体フレネル
            } else {
                double f5 = std::pow(1.0 - cos_h, 5.0);
                fresnel = mat.color + (Vec3(1.0) - mat.color) * f5;   // Schlick：F0 = 金属の色、斜めほど白っぽく
            }
            throughput = throughput * fresnel * g2_over_g1;
            // 遮られて失われた光（1 − E）を F0 の色で足し戻す（粗い金属が暗くなりすぎない）
            if (METAL_MS && mat.ms_ready) {
                double E = std::max(1e-3, mat.ms->eval(wo_l.z));
                throughput = throughput * (Vec3(1.0) + mat.ms_F0 * ((1.0 - E) / E));
            }
            r = {rec.pos + gn * 1e-4, next_dir};
            specular_path = true;
        }
        // 3. 拡散反射（ランバートBRDF + クリアコート風スペキュラ）
        else {
            // クリアコート（表面の透明な塗膜）：GGX の微小面で反射する層（写実モードだけ）
            //   微小面の法線 m を VNDF で引き、塗膜（屈折率 1.5）のフレネル F(wo·m) × clearcoat の確率で
            //   白い映り込み（色は掛けない）、残りは下の色の層（ランバート）へ。重み = G2/G1
            //   イラスト風ではツヤは直接描いたハイライトで表すので、確率的な映り込みはしない
            //   参考: PBRT v4 14.3「Layered BxDFs」（ここでは層の間の往復は省いた簡易版）
            bool coat = false;
            if (!ILLUST && mat.clearcoat > 0.0) {
                double alpha = std::max(1e-3, mat.roughness * mat.roughness);
                Vec3 t, b;
                onb(n, t, b);
                Vec3 wo_l((-unit_d).dot(t), (-unit_d).dot(b), (-unit_d).dot(n));
                if (wo_l.z <= 0.0) wo_l.z = 1e-4;
                wo_l = wo_l.normalize();
                double u1 = rng.next(), u2 = rng.next();
                Vec3 m_l = sample_ggx_vndf(wo_l, alpha, u1, u2);
                if (rng.next() < fresnel_dielectric(wo_l.dot(m_l), CLEARCOAT_IOR) * mat.clearcoat) {
                    coat = true;
                    Vec3 wi_l = reflect(-wo_l, m_l);
                    if (wi_l.z <= 0.0) break;
                    Vec3 next_dir = (t * wi_l.x + b * wi_l.y + n * wi_l.z).normalize();
                    if (next_dir.dot(gn) <= 0) break;
                    double lo = smith_lambda(wo_l, alpha), li = smith_lambda(wi_l, alpha);
                    throughput = throughput * ((1.0 + lo) / (1.0 + lo + li));
                    r = {rec.pos + gn * 1e-4, next_dir};
                    specular_path = true;
                }
            }
            if (!coat) {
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

// 描画の進捗表示（タイル単位）。端末なら同じ行を \r で書き換え、ログ（リダイレクト先）なら 10% ごとに1行
struct Progress {
    int total;
    double t0;
    bool tty;
    std::atomic<int> done{0};
    std::atomic<int> next_report;   // ログ出力時の次の報告しきい値（行数）
    std::atomic<double> last_print{0.0};   // 端末出力の間引き用
    const char* unit;   // 単位の名前（"タイル" など）
    Progress(int total_units, const char* unit_name = "行")
        : total(total_units), t0(omp_get_wtime()), tty(isatty(fileno(stderr))),
          next_report(std::max(1, total_units / 10)), unit(unit_name) {}
    // 1単位（行・タイル）描き終わるたびに呼ぶ（どのスレッドからでもよい）
    void unit_done() {
        int d = ++done;
        double now = omp_get_wtime();
        if (tty) {
            // 0.2 秒に1回だけ表示（毎行出すと端末への出力のほうが重くなる）
            if (d != total && now - last_print < 0.2) return;
            #pragma omp critical(progress_print)
            {
                if (d == total || now - last_print >= 0.2) {
                    last_print = now;
                    print(d, now, '\r');
                    if (d == total) std::fputc('\n', stderr);
                }
            }
        } else {
            if (d == total) {   // 最後は必ず表示（100%）
                #pragma omp critical(progress_print)
                print(d, now, '\n');
                return;
            }
            int th = next_report.load();
            if (d < th) return;
            // しきい値を越えた最初のスレッドだけが表示する
            if (next_report.compare_exchange_strong(th, th + std::max(1, total / 10))) {
                #pragma omp critical(progress_print)
                print(d, now, '\n');
            }
        }
    }
    void print(int d, double now, char end) const {
        double el = now - t0;
        double frac = (double)d / total;
        // 残り時間 = ここまでの速さが続くと仮定した単純な見積もり
        double remain = frac > 0 ? el * (1.0 - frac) / frac : 0.0;
        std::fprintf(stderr, "  描画中 %3d%% (%d/%d %s) 経過 %.1f s / 残り約 %.1f s%s%c",
                     (int)(frac * 100.0), d, total, unit, el, remain, end == '\r' ? "   " : "", end);
        std::fflush(stderr);
    }
};

// 0〜1 の値を viridis 風の色（暗い紫 → 青 → 緑 → 黄）にする。明るさが単調に増えるので白黒印刷でも読める
Vec3 heat_color(double t) {
    static const double stops[5][3] = {
        {68, 1, 84}, {59, 82, 139}, {33, 145, 140}, {94, 201, 98}, {253, 231, 37}};
    t = std::clamp(t, 0.0, 1.0) * 4.0;
    int i = std::min(3, (int)t);
    double f = t - i;
    return Vec3(stops[i][0] + (stops[i + 1][0] - stops[i][0]) * f,
                stops[i][1] + (stops[i + 1][1] - stops[i][1]) * f,
                stops[i][2] + (stops[i + 1][2] - stops[i][2]) * f) / 255.0;
}

// --heatmap: カメラからの1本目のレイで、BVH のノードを何個調べたかを色にする
//   SAH や近い子優先の効果、「どこが重いか」（細い鎖が重なる所、蝶のふち など）が目で見える
//   参考: PBRT v4 7.3, Aila & Laine "Understanding the Efficiency of Ray Traversal on GPUs" (2009)
int render_heatmap(const BVH& bvh, int W, int H, int SPP, bool ICON, const Vec3& cam_pos,
                   const Vec3& forward, const Vec3& right, const Vec3& up, double half_w, double half_h,
                   const std::string& out_path, double t_render) {
    int spp = std::max(1, SPP);
    std::vector<double> cost((size_t)W * H, 0.0), tri_cost((size_t)W * H, 0.0);
    std::cout << "Heatmap " << W << "x" << H << " (" << spp << " rays/pixel)..." << std::endl;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            RNG rng = RNG::for_pixel(x, y);
            TraversalStats st;
            for (int s = 0; s < spp; ++s) {
                double u = ((x + rng.next()) / W * 2.0 - 1.0) * half_w;
                double v = ((1.0 - (y + rng.next()) / H) * 2.0 - 1.0) * half_h;
                Vec3 dir = (forward + right * u + up * v).normalize();
                HitRecord rec;
                bvh.hit_counted({cam_pos, dir}, rec, st);
            }
            cost[(size_t)y * W + x] = (double)st.nodes / spp;
            tri_cost[(size_t)y * W + x] = (double)st.tris / spp;
        }
    }
    // 色の目盛り：一部の極端なピクセルに引っ張られないよう、上位 1% の値を「黄色」に合わせる
    std::vector<double> sorted = cost;
    size_t k = std::min(sorted.size() - 1, (size_t)(sorted.size() * 0.99));
    std::nth_element(sorted.begin(), sorted.begin() + k, sorted.end());
    double scale = std::max(1.0, sorted[k]);
    double sum = 0, sum_t = 0, mx = 0;
    for (size_t i = 0; i < cost.size(); ++i) { sum += cost[i]; sum_t += tri_cost[i]; mx = std::max(mx, cost[i]); }

    std::vector<unsigned char> img((size_t)W * H * 3);
    for (size_t i = 0; i < cost.size(); ++i) {
        Vec3 c = heat_color(cost[i] / scale);
        img[i * 3 + 0] = (unsigned char)(c.x * 255.99);
        img[i * 3 + 1] = (unsigned char)(c.y * 255.99);
        img[i * 3 + 2] = (unsigned char)(c.z * 255.99);
    }
    std::time_t now = std::time(nullptr);
    char stamp[32];
    std::strftime(stamp, sizeof(stamp), "%Y-%m-%d-%H%M%S", std::localtime(&now));
    std::string out_name = !out_path.empty() ? out_path
                         : std::string(stamp) + (ICON ? "-murasame-icon-heatmap.png" : "-murasame-heatmap.png");
    if (!stbi_write_png(out_name.c_str(), W, H, 3, img.data(), W * 3)) {
        std::cerr << "PNG の書き出しに失敗しました: " << out_name << std::endl;
        return 1;
    }
    std::printf("Heatmap: 1レイあたり ノード 平均 %.1f / 最大 %.1f、三角形 平均 %.1f（黄色 = %.0f ノード以上）\n",
                sum / cost.size(), mx, sum_t / cost.size(), scale);
    std::cout << "Saved " << out_name << "! (" << omp_get_wtime() - t_render << " s)" << std::endl;
    return 0;
}

// ACES Filmic（Narkowicz 近似）トーンマッピング
double aces(double x) {
    const double a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return std::clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

// ---- デノイズ（エッジを止める À-Trous ウェーブレットフィルタ）----
//   make DENOISE=1 で有効（既定 0 = 無効、出力は従来と完全一致）
//   トーンマップ前の明るさ（線形）に、5x5 の B3 スプラインのぼかしを「穴あき（à trous）」で
//   間隔 1, 2, 4, 8, 16 ピクセルと広げながら 5 回かける。重みは
//     ・法線が違う   → 小さく（面の折れ目を残す）
//     ・奥行きが違う → 小さく（重なった部品の境目を残す）
//     ・部品（obj）が違う → 0（ビーズと鎖が混ざらない）
//     ・明るさが違う → 小さく。ただし「そのピクセルがどれくらいノイズっぽいか（分散）」で割るので、
//       ノイズの大きい所ほど強く、収束した所ほど弱くかかる
//   参考: Dammertz et al. "Edge-Avoiding À-Trous Wavelet Transform for fast Global Illumination Filtering" (HPG 2010)
//         Schied et al. "Spatiotemporal Variance-Guided Filtering"（SVGF, HPG 2017）の分散による重み
#ifndef MURASAME_DENOISE
#define MURASAME_DENOISE 0
#endif
constexpr bool   DENOISE    = MURASAME_DENOISE != 0;
constexpr int    DN_ITER    = 5;       // 回数（間隔 1,2,4,…,2^(DN_ITER-1)）
constexpr double DN_SIGMA_L = 4.0;     // 明るさの差の許容（標準偏差の何倍まで同じとみなすか、SVGF の値）
constexpr double DN_SIGMA_N = 128.0;   // 法線の重み (n·n')^σ_n（SVGF の値）
constexpr double DN_SIGMA_Z = 0.01;    // 奥行きの差の許容（奥行き × 距離[px] に対する割合）
constexpr double DN_SIGMA_A = 0.05;    // アルベド（素材の色）の差の許容（模様と本体の境目を残す）

struct GBuffer {               // カメラから見た1本目の交差（ピクセル中心）
    std::vector<Vec3> normal;
    std::vector<double> depth;
    std::vector<int> id;       // obj 番号、-1 は背景（フィルタしない）
    std::vector<Vec3> albedo;  // 素材の色（ピクセル内 2x2 の平均。境目のピクセルは中間の色になる）
};

inline double luminance(const Vec3& c) { return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z; }

void denoise_atrous(int W, int H, std::vector<Vec3>& col, std::vector<double>& var, const GBuffer& g) {
    static const double h[5] = {1.0 / 16, 1.0 / 4, 3.0 / 8, 1.0 / 4, 1.0 / 16};
    std::vector<Vec3> col2(col.size());
    std::vector<double> var2(var.size()), varf(var.size());
    for (int it = 0; it < DN_ITER; ++it) {
        const int step = 1 << it;
        // 分散を 3x3 で少しならしてから使う（1ピクセルの分散の推定はそれ自体がノイズっぽいので）
        #pragma omp parallel for schedule(dynamic, 4)
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                size_t i = (size_t)y * W + x;
                double s = 0, ws = 0;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        int xx = x + dx, yy = y + dy;
                        if (xx < 0 || yy < 0 || xx >= W || yy >= H) continue;
                        size_t j = (size_t)yy * W + xx;
                        if (g.id[j] != g.id[i]) continue;
                        double w = h[dx + 2] * h[dy + 2];
                        s += var[j] * w; ws += w;
                    }
                varf[i] = ws > 0 ? s / ws : var[i];
            }
        #pragma omp parallel for schedule(dynamic, 4)
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                size_t i = (size_t)y * W + x;
                if (g.id[i] < 0) { col2[i] = col[i]; var2[i] = var[i]; continue; }
                const double lp = luminance(col[i]);
                const double sl = DN_SIGMA_L * std::sqrt(std::max(varf[i], 0.0)) + 1e-6;
                Vec3 sum(0); double wsum = 0, vsum = 0;
                for (int ky = -2; ky <= 2; ++ky)
                    for (int kx = -2; kx <= 2; ++kx) {
                        int xx = x + kx * step, yy = y + ky * step;
                        if (xx < 0 || yy < 0 || xx >= W || yy >= H) continue;
                        size_t j = (size_t)yy * W + xx;
                        if (g.id[j] != g.id[i]) continue;
                        double dist = step * std::sqrt((double)(kx * kx + ky * ky));
                        double wn = std::pow(std::max(0.0, g.normal[i].dot(g.normal[j])), DN_SIGMA_N);
                        double wz = std::exp(-std::abs(g.depth[i] - g.depth[j]) / (DN_SIGMA_Z * g.depth[i] * dist + 1e-9));
                        double wl = std::exp(-std::abs(lp - luminance(col[j])) / sl);
                        Vec3 da = g.albedo[i] - g.albedo[j];
                        double wa = std::exp(-std::max({std::abs(da.x), std::abs(da.y), std::abs(da.z)}) / DN_SIGMA_A);
                        double w = h[kx + 2] * h[ky + 2] * wn * wz * wl * wa;
                        if (j == i) w = h[2] * h[2];       // 自分自身の重みは必ず残す
                        sum = sum + col[j] * w; wsum += w; vsum += w * w * var[j];
                    }
                col2[i] = sum / wsum;
                var2[i] = vsum / (wsum * wsum);   // 重み付き平均の分散（独立とみなす）→ 次の回はより弱くかかる
            }
        col.swap(col2); var.swap(var2);
    }
}

// 閉じたメッシュの三角形が「内向き」（裏返し）に作られていたら、向きをそろえて外向きにする
//   透過物は「表から当たった = 入る」「裏から当たった = 出る」で屈折率の比と吸収を切り替えるので、
//   三角形の巻き順が逆だと、カメラからのレイがいきなり「中から出る」扱いになる
//   （屈折率が逆数になり、カメラからの距離ぶん Beer–Lambert で吸収されてしまう）。
//   判定: 発散定理で符号つき体積 V = Σ v0·(v1×v2)/6 を求め、負なら内向き。
//   閉じていない（ふちのある）メッシュは体積に意味がないので触らない。戻り値 = 裏返したか
bool fix_inward_mesh(const tinyobj::shape_t& shape, std::vector<Triangle>& tris, size_t first) {
    if (tris.size() <= first) return false;
    // 閉じているか：すべての辺がちょうど2つの三角形に共有されている
    std::vector<std::pair<int, int>> edges;
    size_t off = 0;
    for (size_t f = 0; f < shape.mesh.num_face_vertices.size(); ++f) {
        int fv = shape.mesh.num_face_vertices[f];
        if (fv == 3) {
            for (int e = 0; e < 3; ++e) {
                int a = shape.mesh.indices[off + e].vertex_index;
                int b = shape.mesh.indices[off + (e + 1) % 3].vertex_index;
                edges.emplace_back(std::min(a, b), std::max(a, b));
            }
        }
        off += fv;
    }
    std::sort(edges.begin(), edges.end());
    for (size_t i = 0; i < edges.size();) {
        size_t j = i;
        while (j < edges.size() && edges[j] == edges[i]) ++j;
        if (j - i != 2) return false;   // ふち（1回）や3枚以上の共有 → 閉じていない
        i = j;
    }
    double vol = 0.0;
    for (size_t i = first; i < tris.size(); ++i)
        vol += tris[i].v0.dot(tris[i].v1.cross(tris[i].v2)) / 6.0;
    if (vol >= 0.0) return false;
    for (size_t i = first; i < tris.size(); ++i) {
        std::swap(tris[i].v1, tris[i].v2);   // 巻き順を逆に → 面法線 e1×e2 が外向きになる
        std::swap(tris[i].n1, tris[i].n2);
    }
    return true;
}

// 白い炉のテスト（white furnace test）: make furnace
//   F = 1 の真っ白な金属は、エネルギーを失わないなら「どこから見ても返す光の割合 = 1」のはず。
//   補正なしの E(μ) と、補正ありで別の乱数を使って測り直した値（≈ 1 になれば正しい）を表にする
int furnace_test() {
    const double roughs[] = {0.18, 0.3, 0.5, 0.7, 1.0};
    const double mus[] = {0.1, 0.3, 0.5, 0.7, 0.9};
    std::printf("roughness  alpha | 補正なし E(μ):  μ=0.1   0.3   0.5   0.7   0.9 | 平均E_avg | 補正あり:  μ=0.1   0.5   0.9\n");
    for (double rg : roughs) {
        double alpha = std::max(1e-3, rg * rg);
        GGXEnergy tab;
        tab.build(alpha);
        double avg = 0.0;   // E_avg = 2 ∫ E(μ) μ dμ（いろんな向きから来る光の平均）
        for (int i = 0; i < GGXEnergy::N; ++i) {
            double mu = (i + 0.5) / GGXEnergy::N;
            avg += 2.0 * tab.E[i] * mu / GGXEnergy::N;
        }
        std::printf("   %.2f   %.3f |               ", rg, alpha);
        for (double mu : mus) std::printf(" %.3f", tab.eval(mu));
        std::printf(" |   %.3f   |          ", avg);
        RNG rng(777);   // 表を作ったのとは別の乱数で測り直す
        for (double mu : {0.1, 0.5, 0.9}) {
            double E = std::max(1e-3, tab.eval(mu));
            double e = GGXEnergy::estimate(mu, alpha, rng, 1 << 16);
            std::printf(" %.3f", e * (1.0 + (1.0 - E) / E));
        }
        std::printf("\n");
    }
    return 0;
}

int main(int argc, char** argv) {
#ifdef MURASAME_FURNACE_TEST
    (void)argc; (void)argv;
    return furnace_test();
#endif
    // 使い方: ./render [SPP] [幅] [高さ] [icon] [-o 出力ファイル名]
    //   例: ./render 256 800 1200        … 従来どおり全体（日時-murasame.png）
    //       ./render 512 1024 1024 icon  … SNSアイコン（日時-murasame-icon.png）
    //       ./render 64 512 512 icon -o test.png  … 出力ファイル名を指定（-o はどの位置に書いてもよい）
    //       ./render 4 512 512 icon --heatmap     … BVH 走査コストのヒートマップ（日時-murasame-icon-heatmap.png）
    // -o などのオプションを先に取り除き、残りを従来どおり位置で解釈する（既存の引数の意味は変えない）
    std::string out_path;   // 空なら従来どおり日時から名前を作る
    bool HEATMAP = false;   // --heatmap: 色の代わりに「1本目のレイで BVH を何ノード調べたか」を描く（デバッグ用）
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-o") {
            if (i + 1 >= argc) {
                std::cerr << "-o のあとに出力ファイル名を書いてください（例: -o out.png）" << std::endl;
                return 1;
            }
            out_path = argv[++i];
        } else if (a == "--heatmap") {
            HEATMAP = true;
        } else {
            args.push_back(a);
        }
    }
    int SPP = args.size() > 0 ? std::atoi(args[0].c_str()) : 128;
    int W   = args.size() > 1 ? std::atoi(args[1].c_str()) : 800;
    int H   = args.size() > 2 ? std::atoi(args[2].c_str()) : 1200;
    bool ICON = args.size() > 3 && args[3] == "icon";
    double t_start = omp_get_wtime();   // 経過時間の内訳表示用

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
            if (METAL_FRESNEL == 1) {
                double e[3], kk[3];
                for (int c = 0; c < 3; ++c) artist_to_conductor(mat.color[c], GOLD_EDGE_TINT[c], e[c], kk[c]);
                mat.eta = Vec3(e[0], e[1], e[2]); mat.k = Vec3(kk[0], kk[1], kk[2]);
            } else if (METAL_FRESNEL == 2) {
                mat.eta = GOLD_ETA; mat.k = GOLD_K;
                mat.color = fresnel_conductor(1.0, GOLD_ETA, GOLD_K);   // ハイライトの色味なども実測の正面色に揃える
            }
        } else if (has("Gem")) {
            // ピンクの宝石（透過）
            mat.color = srgb(245, 150, 200);
            mat.transmission = 0.92; mat.roughness = 0.03; mat.ior = 1.65;
            mat.absorb_dist = GEM_ABSORB_DIST;
            mat.abbe = DISPERSION ? GEM_ABBE : 0.0;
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
        if (METAL_MS && mat.metallic > 0.0) {
            auto tab = std::make_shared<GGXEnergy>();
            tab->build(std::max(1e-3, mat.roughness * mat.roughness));
            mat.ms = tab;
            mat.ms_F0 = (mat.k.x + mat.k.y + mat.k.z > 0.0) ? fresnel_conductor(1.0, mat.eta, mat.k) : mat.color;
            mat.ms_ready = true;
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
        const size_t shape_first = tris.size();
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
        if (fix_inward_mesh(shape, tris, shape_first))
            std::cout << "Fixed inward-facing mesh: " << shape.name << "（三角形の向きを裏返しました）" << std::endl;
    }

    double t_loaded = omp_get_wtime();
    std::cout << "Loaded triangles: " << tris.size() << " (" << (int)((t_loaded - t_start) * 1000) << " ms)" << std::endl;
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
    double t_build = omp_get_wtime();
    bvh.build(std::move(tris));
    std::cout << "BVH: " << bvh.nodes.size() << " nodes, depth " << bvh.max_depth << ", built in "
              << (int)((omp_get_wtime() - t_build) * 1000) << " ms" << std::endl;
    if (bvh.max_depth >= BVH::STACK_SIZE) {
        std::cerr << "BVH が深すぎます（" << bvh.max_depth << "）。STACK_SIZE を増やしてください" << std::endl;
        return 1;
    }
    double t_render = omp_get_wtime();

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

    if (HEATMAP) return render_heatmap(bvh, W, H, SPP, ICON, cam_pos, forward, right, up, half_w, half_h,
                                       out_path, t_render);

    std::cout << "Rendering " << W << "x" << H << " (" << SPP << " spp) with "
              << omp_get_max_threads() << " threads..." << std::endl;

    // タイル（TILE x TILE ピクセル）単位で並列化する
    //   行単位より仕事の粒がそろい、重い所（蝶の中央）が1スレッドに偏りにくい。
    //   近いピクセルは BVH の同じノードを通るので、キャッシュにも乗りやすい（PBRT v4 1.3.4 も 16x16 のタイル）
    //   乱数はピクセルごとなので、タイルの大きさやスレッド数を変えても画像は同じ
    // 1ピクセルの仕上げ（線形の明るさ → 彩度補正 → トーンマップ → 8bit）。デノイズするときは描画のあとにまとめて呼ぶ
    auto finish_pixel = [&](int x, int y, Vec3 col, int hits) {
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
    };
    // デノイズ用: 線形の色・平均の分散・当たった数をとっておく
    std::vector<Vec3> dn_col(DENOISE ? (size_t)W * H : 0);
    std::vector<double> dn_var(DENOISE ? (size_t)W * H : 0);
    std::vector<int> dn_hits(DENOISE ? (size_t)W * H : 0);

    constexpr int TILE = 16;
    const int tiles_x = (W + TILE - 1) / TILE, tiles_y = (H + TILE - 1) / TILE;
    const int n_tiles = tiles_x * tiles_y;
    Progress progress(n_tiles, "タイル");
    #pragma omp parallel for schedule(dynamic, 1)
    for (int ti = 0; ti < n_tiles; ++ti) {
        const int x0 = (ti % tiles_x) * TILE, y0 = (ti / tiles_x) * TILE;
        const int x1 = std::min(W, x0 + TILE), y1 = std::min(H, y0 + TILE);
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                RNG rng = RNG::for_pixel(x, y);   // ピクセルごとに独立した乱数
                Vec3 col(0);
                double lum_sq = 0;   // デノイズ用: 明るさの2乗の和（分散の推定）
                int hits = 0;   // カメラから直接モデルに当たったサンプル数（背景との境界のアンチエイリアス用）
                for (int s = 0; s < SPP; ++s) {
                    // サンプル位置はピクセルフィルタの形どおりにばらまく（Box なら従来どおりピクセル内で一様）
                    double u = ((x + pixel_jitter(rng)) / W * 2.0 - 1.0) * half_w;
                    double v = ((1.0 - (y + pixel_jitter(rng)) / H) * 2.0 - 1.0) * half_h;
                    Vec3 dir = (forward + right * u + up * v).normalize();
                    Vec3 c;
                    if (ICON) {
                        // 1本目の交差をここで1回だけ求め、当たったらそのまま trace に渡す
                        // （以前は「当たったか」を調べたあと trace の中でもう一度同じレイを走査していた）
                        HitRecord probe;
                        if (!bvh.hit({cam_pos, dir}, probe)) continue;  // 背景は後で単色で塗る
                        ++hits;
                        c = trace({cam_pos, dir}, bvh, mats, rng, 10, &probe);
                    } else {
                        c = trace({cam_pos, dir}, bvh, mats, rng, 10);
                    }
                    // ホタル（極端に明るい点）を抑える
                    double m = std::max({c.x, c.y, c.z});
                    if (m > 20.0) c = c * (20.0 / m);
                    col = col + c;
                    if (DENOISE) { double l = luminance(c) * EXPOSURE; lum_sq += l * l; }
                }
                int n = ICON ? std::max(hits, 1) : SPP;
                col = col / (double)n * EXPOSURE;

                if (DENOISE) {
                    // 平均の分散 = (E[L²] − E[L]²) / n
                    size_t i = (size_t)y * W + x;
                    double ml = luminance(col);
                    dn_col[i] = col;
                    dn_var[i] = std::max(0.0, lum_sq / n - ml * ml) / n;
                    dn_hits[i] = hits;
                    continue;
                }
                finish_pixel(x, y, col, hits);
            }
        }
        progress.unit_done();
    }
    if (DENOISE) {
        double t_dn = omp_get_wtime();
        GBuffer g;
        g.normal.assign((size_t)W * H, Vec3(0));
        g.depth.assign((size_t)W * H, INF);
        g.id.assign((size_t)W * H, -1);
        g.albedo.assign((size_t)W * H, Vec3(0));
        #pragma omp parallel for schedule(dynamic, 4)
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                size_t i = (size_t)y * W + x;
                // 法線・奥行き・部品はピクセル中心の1本で、アルベドは 2x2 の4本の平均で（背景は 0）
                // ピクセル中心が背景なら、サンプルの一部が当たっていてもフィルタしない（id = -1 のまま）
                for (int k = 0; k < 5; ++k) {
                    double ox = k == 4 ? 0.5 : 0.25 + 0.5 * (k & 1), oy = k == 4 ? 0.5 : 0.25 + 0.5 * (k >> 1);
                    double u = ((x + ox) / W * 2.0 - 1.0) * half_w;
                    double v = ((1.0 - (y + oy) / H) * 2.0 - 1.0) * half_h;
                    Vec3 dir = (forward + right * u + up * v).normalize();
                    HitRecord rec;
                    if (!bvh.hit({cam_pos, dir}, rec)) continue;
                    if (k < 4) g.albedo[i] = g.albedo[i] + mats[rec.mat_id].color * 0.25;
                    else { g.normal[i] = rec.normal; g.depth[i] = rec.t; g.id[i] = rec.obj; }
                }
            }
        denoise_atrous(W, H, dn_col, dn_var, g);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                size_t i = (size_t)y * W + x;
                finish_pixel(x, y, dn_col[i], dn_hits[i]);
            }
        std::printf("Denoise: À-Trous %d 回 (%.2f s)\n", DN_ITER, omp_get_wtime() - t_dn);
    }
    double t_traced = omp_get_wtime();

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

    double t_outlined = omp_get_wtime();

    // 出力ファイル名：実行日時-murasame.png（例: 2026-12-03-142130-murasame.png）
    // アイコンモードは 2026-12-03-142130-murasame-icon.png
    std::time_t now = std::time(nullptr);
    char stamp[32];
    std::strftime(stamp, sizeof(stamp), "%Y-%m-%d-%H%M%S", std::localtime(&now));
    std::string out_name = !out_path.empty() ? out_path
                         : std::string(stamp) + (ICON ? "-murasame-icon.png" : "-murasame.png");
    if (!stbi_write_png(out_name.c_str(), W, H, 3, img.data(), W * 3)) {
        std::cerr << "PNG の書き出しに失敗しました: " << out_name << std::endl;
        return 1;
    }
    double t_end = omp_get_wtime();
    std::cout << "Saved " << out_name << "! (" << t_end - t_render << " s)" << std::endl;
    // 経過時間の内訳（どこに時間がかかっているかを見る）
    std::printf("Time: 読み込み %.2f s / BVH構築 %.2f s / 描画 %.2f s / 輪郭線 %.2f s / 保存 %.2f s / 合計 %.2f s\n",
                t_loaded - t_start, t_render - t_loaded, t_traced - t_render,
                t_outlined - t_traced, t_end - t_outlined, t_end - t_start);
    return 0;
}