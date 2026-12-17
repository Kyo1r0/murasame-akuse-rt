#define TINYOBJLOADER_IMPLEMENTATION
#include "tiny_obj_loader.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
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
    int prim = -1;   // 当たった三角形の番号（bvh.tris の添字。--heatmap=bloat 用）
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

// 三角形の「箱のムダ」= 三角形の AABB の表面積 ÷ (三角形の面積の2倍)。1 が理想、斜めに細長いほど大きい
inline double triangle_area(const Triangle& t) { return (t.v1 - t.v0).cross(t.v2 - t.v0).length() * 0.5; }
inline AABB triangle_box(const Triangle& t) { AABB b; b.expand(t.v0); b.expand(t.v1); b.expand(t.v2); return b; }
inline double triangle_bloat(const Triangle& t) {
    double a = triangle_area(t);
    return a > 0 ? surface_area(triangle_box(t)) / (2.0 * a) : 1e9;
}

// 凸多角形の面積（三角形を箱で切り取った形に使う）
inline double polygon_area(const std::vector<Vec3>& p) {
    Vec3 acc(0);
    for (size_t i = 1; i + 1 < p.size(); ++i) acc = acc + (p[i] - p[0]).cross(p[i + 1] - p[0]);
    return acc.length() * 0.5;
}

// 凸多角形を「axis 軸の値 = pos」の平面で左右に切り分ける（Sutherland–Hodgman を平面1枚で）
inline void split_polygon(const std::vector<Vec3>& poly, int axis, double pos,
                          std::vector<Vec3>& left, std::vector<Vec3>& right) {
    left.clear(); right.clear();
    size_t n = poly.size();
    for (size_t i = 0; i < n; ++i) {
        const Vec3& a = poly[i];
        const Vec3& b = poly[(i + 1) % n];
        double da = a[axis] - pos, db = b[axis] - pos;
        if (da <= 0) left.push_back(a);
        if (da >= 0) right.push_back(a);
        if ((da < 0 && db > 0) || (da > 0 && db < 0)) {
            double t = da / (da - db);
            Vec3 m = a + (b - a) * t;
            // 誤差で平面から少しずれないように、切り口の座標は pos ちょうどにする
            m = Vec3(axis == 0 ? pos : m.x, axis == 1 ? pos : m.y, axis == 2 ? pos : m.z);
            left.push_back(m);
            right.push_back(m);
        }
    }
}

// BVH の材料：三角形そのものではなく「三角形への参照 + その参照が受け持つ箱」
//   ふつうは 1 三角形 = 1 参照（箱 = 三角形の箱）。--presplit では細長い三角形を箱ごと切り分けて、
//   同じ三角形を指す「小さな箱の参照」を複数作る（三角形の形は変えない）
struct PrimRef {
    AABB box;
    Vec3 c;     // ビン分けに使う代表点（分けていない参照は三角形の重心、分けた参照は箱の中心）
    int tri;    // 元の三角形の番号
};

class BVH {
public:
    std::vector<Triangle> tris;   // 葉の順に並べた三角形（--presplit で分けた三角形は複数の葉に重複して入る）
    std::vector<BVHNode> nodes;
    int max_depth = 0;
    size_t num_input_tris = 0;     // 元の三角形の数（重複を数えない）
    std::vector<int> ref_tri;      // tris[i] が元の何番目の三角形か（--bvh-stats 用）
    std::vector<AABB> ref_box;     // tris[i] の参照が受け持つ箱（分けていなければ三角形の箱）

    // presplit > 0 なら、箱のムダがそれを超える三角形を事前に分割してから作る（Early Split Clipping）
    void build(std::vector<Triangle>&& input_tris, double presplit = 0.0) {
        std::vector<Triangle> src = std::move(input_tris);
        num_input_tris = src.size();
        refs.clear();
        refs.reserve(src.size());
        for (int i = 0; i < (int)src.size(); ++i) {
            if (presplit > 0.0 && triangle_bloat(src[i]) > presplit) split_reference(src[i], i, presplit);
            else refs.push_back({triangle_box(src[i]), src[i].centroid(), i});
        }
        nodes.clear();
        nodes.reserve(refs.size() * 2);
        build_recursive(0, (int)refs.size(), 1);
        // 葉が直接三角形を持つように並べ替える（走査は今までどおり tris[node.start + i] を見るだけ）
        tris.clear(); ref_tri.clear(); ref_box.clear();
        tris.reserve(refs.size());
        for (const auto& r : refs) { tris.push_back(src[r.tri]); ref_tri.push_back(r.tri); ref_box.push_back(r.box); }
        refs.clear(); refs.shrink_to_fit();
    }

    // 一番手前の交差を探す
    bool hit(const Ray& r, HitRecord& rec) const { return traverse<false>(r, rec, false, nullptr); }
    // 何かに当たるかだけ知りたい（影の判定）。最初に見つかった時点で終わる
    bool occluded(const Ray& r) const { HitRecord tmp; return traverse<false>(r, tmp, true, nullptr); }
    // hit と同じだが、調べたノード数・三角形数を数える（ヒートマップ用。通常の描画では使わない）
    bool hit_counted(const Ray& r, HitRecord& rec, TraversalStats& st) const { return traverse<true>(r, rec, false, &st); }
    // occluded と同じだが数える（--heatmap=shadow 用）
    bool occluded_counted(const Ray& r, TraversalStats& st) const { HitRecord tmp; return traverse<true>(r, tmp, true, &st); }

private:
    static constexpr int SAH_BINS = 16;
    static constexpr int MAX_LEAF = 4;
    static constexpr int PRESPLIT_MAX_LEVEL = 8;   // 1 三角形あたり最大 2^8 = 256 個の参照まで
public:
    static constexpr int STACK_SIZE = 128;
private:
    static constexpr double COST_TRAVERSE = 1.0;   // ノード1つ調べるコスト（三角形1つを 1 とした相対値）
    std::vector<PrimRef> refs;   // 構築中だけ使う

    // 三角形を「箱のいちばん長い軸の真ん中」で切っていき、切り口ごとのぴったりした箱を参照として登録する
    //   斜めに長さ L・幅 w の針のような三角形なら、半分に切るたびに長さが半分 → 箱のムダもほぼ半分になる
    //   参考: Ernst & Greiner "Early Split Clipping for Bounding Volume Hierarchies" (2007)
    void split_reference(const Triangle& t, int tri_index, double max_bloat) {
        struct Item { std::vector<Vec3> poly; int level; };
        std::vector<Item> stack;
        stack.push_back({{t.v0, t.v1, t.v2}, 0});
        std::vector<Vec3> l, r;
        while (!stack.empty()) {
            Item it = std::move(stack.back()); stack.pop_back();
            AABB b;
            for (const auto& p : it.poly) b.expand(p);
            double area = polygon_area(it.poly);
            double bloat = area > 0 ? surface_area(b) / (2.0 * area) : 1e9;
            if (it.level >= PRESPLIT_MAX_LEVEL || bloat <= max_bloat || area <= 0) {
                refs.push_back({b, (b.bmin + b.bmax) * 0.5, tri_index});
                continue;
            }
            Vec3 e = b.bmax - b.bmin;
            int axis = (e.x > e.y && e.x > e.z) ? 0 : (e.y > e.z ? 1 : 2);
            split_polygon(it.poly, axis, (b.bmin[axis] + b.bmax[axis]) * 0.5, l, r);
            if (l.size() >= 3) stack.push_back({l, it.level + 1});
            if (r.size() >= 3) stack.push_back({r, it.level + 1});
        }
    }

    int build_recursive(int start, int end, int depth) {
        max_depth = std::max(max_depth, depth);
        int node_idx = (int)nodes.size();
        nodes.emplace_back();
        AABB box, cbox;   // cbox = 代表点の範囲（ビンの割り当てに使う）
        for (int i = start; i < end; ++i) {
            box.expand(refs[i].box);
            cbox.expand(refs[i].c);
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
                int b = std::min(SAH_BINS - 1, (int)((refs[i].c[axis] - lo) * scale));
                bin_cnt[b]++;
                bin_box[b].expand(refs[i].box);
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
            auto it = std::partition(refs.begin() + start, refs.begin() + end,
                [&](const PrimRef& pr) {
                    int b = std::min(SAH_BINS - 1, (int)((pr.c[axis] - lo) * scale));
                    return b <= best_split;
                });
            mid = (int)(it - refs.begin());
        } else {
            // 代表点がすべて同じ点（縮退）→ 個数で半分に割る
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
                        rec.prim = node.start + i;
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

// --bvh-stats: BVH の「質」を数字で見る
//   SAH コスト = 「ランダムなレイが根の箱に当たったとき、平均で何回の判定（ノード + 三角形）をしそうか」の見積もり
//     = Σ_内部ノード SA(n)/SA(根)·C_trav + Σ_葉 SA(l)/SA(根)·(三角形数)
//   三角形の「箱のムダ」= 三角形の AABB の表面積 ÷ (三角形の面積の2倍)。軸に沿った平らな三角形なら 1、
//     斜めに細長いほど大きくなる（箱の中身がスカスカ → レイが箱には当たるのに三角形には当たらない）
//   参考: PBRT v4 7.3.2, Aila, Karras & Laine "On Quality Metrics of Bounding Volume Hierarchies" (HPG 2013)
//   --presplit で分けた三角形は「分けた箱の表面積の合計」で数える（分けた効果がこの数字に出る）
void print_bvh_stats(const BVH& bvh, const std::vector<std::string>& mat_names) {
    const auto& nodes = bvh.nodes;
    double root_sa = surface_area(nodes[0].box);
    double sah = 0.0;
    int leaves = 0, leaf_tris = 0, max_leaf = 0;
    int hist[9] = {0};   // 葉の三角形数の分布（8以上はまとめる）
    for (const auto& n : nodes) {
        double w = root_sa > 0 ? surface_area(n.box) / root_sa : 0.0;
        if (n.count > 0) {
            sah += w * n.count;
            ++leaves; leaf_tris += n.count; max_leaf = std::max(max_leaf, n.count);
            hist[std::min(n.count, 8)]++;
        } else {
            sah += w * 1.0;   // COST_TRAVERSE と同じ 1
        }
    }
    std::printf("BVH stats: ノード %zu（葉 %d）、深さ %d、葉の三角形 平均 %.2f / 最大 %d\n",
                nodes.size(), leaves, bvh.max_depth, leaves ? (double)leaf_tris / leaves : 0.0, max_leaf);
    std::printf("  葉の三角形数の分布:");
    for (int i = 1; i <= 8; ++i) std::printf(" %d%s:%d", i, i == 8 ? "+" : "", hist[i]);
    std::printf("\n  SAH コスト（小さいほど良い）: %.2f\n", sah);

    if (bvh.tris.size() != bvh.num_input_tris)
        std::printf("  参照の数: %zu（元の三角形 %zu、--presplit で %.2f 倍）\n", bvh.tris.size(), bvh.num_input_tris,
                    (double)bvh.tris.size() / std::max<size_t>(1, bvh.num_input_tris));
    // 元の三角形ごとに「その三角形を受け持つ箱の表面積の合計」を集める
    std::vector<double> box_sa(bvh.num_input_tris, 0.0);
    std::vector<int> first(bvh.num_input_tris, -1);   // 元の三角形 → tris の中の代表（どれか1つ）
    for (size_t i = 0; i < bvh.tris.size(); ++i) {
        int o = bvh.ref_tri[i];
        box_sa[o] += surface_area(bvh.ref_box[i]);
        if (first[o] < 0) first[o] = (int)i;
    }
    // マテリアルごとに「箱のムダ」を集計
    struct Acc { int n = 0, bad = 0; double box_sa = 0, tri_sa = 0; std::vector<double> ratios; };
    std::vector<Acc> acc(std::max<size_t>(1, mat_names.size()));
    std::vector<double> all;
    for (size_t o = 0; o < bvh.num_input_tris; ++o) {
        if (first[o] < 0) continue;
        const Triangle& t = bvh.tris[first[o]];
        double tri_area = triangle_area(t);
        double bsa = box_sa[o];
        double ratio = tri_area > 0 ? bsa / (2.0 * tri_area) : 1e9;
        Acc& a = acc[std::min((size_t)t.mat_id, acc.size() - 1)];
        a.n++; a.box_sa += bsa; a.tri_sa += 2.0 * tri_area; a.ratios.push_back(ratio);
        if (ratio > 10.0) a.bad++;
        all.push_back(ratio);
    }
    auto median = [](std::vector<double> v) {
        if (v.empty()) return 0.0;
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        return v[v.size() / 2];
    };
    std::printf("  三角形の箱のムダ（AABB 表面積 ÷ 三角形面積×2、1 が理想）: 中央値 %.2f\n", median(all));
    std::printf("  %-28s %7s %8s %8s %10s\n", "material", "tris", "median", ">10x", "box/area");
    for (size_t m = 0; m < acc.size(); ++m) {
        const Acc& a = acc[m];
        if (a.n == 0) continue;
        std::string name = m < mat_names.size() ? mat_names[m] : "(default)";
        std::printf("  %-28s %7d %8.2f %8d %10.2f\n", name.c_str(), a.n, median(a.ratios), a.bad,
                    a.tri_sa > 0 ? a.box_sa / a.tri_sa : 0.0);
    }
}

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
    // 被写界深度（薄レンズ）。aperture = 0 ならピンホール（今までどおり、すべてにピントが合う）
    double aperture = 0.0;   // レンズの半径（構図を合わせた範囲の大きさに対する割合。0.02 くらいから）
    double focus = 0.0;      // ピントの位置：構図の中心から奥へのずれ（同じく大きさに対する割合。－で手前）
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

// --camera ファイル名: カメラ（構図）を key=value 形式のテキストで上書きする
//   書いたキーだけが変わり、書かなかったキーは通常 / アイコンの既定値のまま。# から行末まではコメント
//   例（cameras/example.txt）:
//     yaw = 30        # 左右の振り（度）
//     pitch = 10
//     fov = 24
//     frame = butterfly   # butterfly（蝶だけに合わせる）か all（全体）
// 読めたら true。おかしな行があれば理由を表示して false
bool load_camera_file(const std::string& path, CamParams& cp) {
    std::ifstream in(path);
    if (!in) { std::cerr << "カメラ設定ファイルを開けません: " << path << std::endl; return false; }
    auto trim = [](std::string t) {
        size_t a = t.find_first_not_of(" \t\r"), b = t.find_last_not_of(" \t\r");
        return a == std::string::npos ? std::string() : t.substr(a, b - a + 1);
    };
    std::string line;
    int lineno = 0;
    while (std::getline(in, line)) {
        ++lineno;
        size_t hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        line = trim(line);
        if (line.empty()) continue;
        size_t eq = line.find('=');
        if (eq == std::string::npos) {
            std::cerr << path << ":" << lineno << ": 「キー = 値」の形になっていません: " << line << std::endl;
            return false;
        }
        std::string key = trim(line.substr(0, eq)), val = trim(line.substr(eq + 1));
        if (key == "frame") {
            if (val == "butterfly") cp.frame_butterfly = true;
            else if (val == "all") cp.frame_butterfly = false;
            else { std::cerr << path << ":" << lineno << ": frame は butterfly か all です: " << val << std::endl; return false; }
            continue;
        }
        char* endp = nullptr;
        double v = std::strtod(val.c_str(), &endp);
        if (val.empty() || *endp != '\0') {
            std::cerr << path << ":" << lineno << ": 数値として読めません: " << key << " = " << val << std::endl;
            return false;
        }
        if      (key == "yaw")     cp.yaw_deg = v;
        else if (key == "pitch")   cp.pitch_deg = v;
        else if (key == "roll")    cp.roll_deg = v;
        else if (key == "margin")  cp.margin = v;
        else if (key == "fov")     cp.fov_deg = v;
        else if (key == "shift_x") cp.shift_x = v;
        else if (key == "shift_y") cp.shift_y = v;
        else if (key == "aperture") cp.aperture = v;
        else if (key == "focus")   cp.focus = v;
        else {
            std::cerr << path << ":" << lineno << ": 知らないキーです: " << key
                      << "（使えるのは yaw pitch roll margin fov shift_x shift_y frame aperture focus）" << std::endl;
            return false;
        }
    }
    if (cp.fov_deg <= 0.0 || cp.fov_deg >= 180.0) { std::cerr << "fov は 0〜180 度の間にしてください" << std::endl; return false; }
    if (cp.margin <= 0.0) { std::cerr << "margin は正の数にしてください" << std::endl; return false; }
    if (cp.aperture < 0.0) { std::cerr << "aperture は 0 以上にしてください" << std::endl; return false; }
    return true;
}

// 今のカメラ設定を、--camera でそのまま読める形で表示する（構図を調整するときの出発点に）
void print_camera(const CamParams& cp) {
    std::printf("Camera: yaw=%g pitch=%g roll=%g margin=%g fov=%g shift_x=%g shift_y=%g frame=%s aperture=%g focus=%g\n",
                cp.yaw_deg, cp.pitch_deg, cp.roll_deg, cp.margin, cp.fov_deg, cp.shift_x, cp.shift_y,
                cp.frame_butterfly ? "butterfly" : "all", cp.aperture, cp.focus);
}

// 正方形 [0,1)^2 の一様乱数を、単位円盤の一様な点に写す（Shirley & Chiu の同心円写像）
//   「半径 = sqrt(u)」の極座標でもよいが、こちらは正方形の近い点が円盤でも近い点に写るので、
//   層別サンプリングや低差異列と組み合わせたときに偏りが出にくい。参考: PBRT v4 A.5.1
inline void concentric_disk(double u1, double u2, double& dx, double& dy) {
    double a = 2.0 * u1 - 1.0, b = 2.0 * u2 - 1.0;
    if (a == 0.0 && b == 0.0) { dx = dy = 0.0; return; }
    double r, theta;
    if (std::abs(a) > std::abs(b)) { r = a; theta = (PI / 4.0) * (b / a); }
    else                           { r = b; theta = PI / 2.0 - (PI / 4.0) * (a / b); }
    dx = r * std::cos(theta);
    dy = r * std::sin(theta);
}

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

// 描画の進捗表示（行単位）。端末なら同じ行を \r で書き換え、ログ（リダイレクト先）なら 10% ごとに1行
struct Progress {
    int total;
    double t0;
    bool tty;
    std::atomic<int> done{0};
    std::atomic<int> next_report;   // ログ出力時の次の報告しきい値（行数）
    std::atomic<double> last_print{0.0};   // 端末出力の間引き用
    Progress(int total_rows) : total(total_rows), t0(omp_get_wtime()), tty(isatty(fileno(stderr))),
                               next_report(std::max(1, total_rows / 10)) {}
    // 1行描き終わるたびに呼ぶ（どのスレッドからでもよい）
    void row_done() {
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
            if (d == total) {   // 最後の1行は必ず表示（100%）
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
        std::fprintf(stderr, "  描画中 %3d%% (%d/%d 行) 経過 %.1f s / 残り約 %.1f s%s%c",
                     (int)(frac * 100.0), d, total, el, remain, end == '\r' ? "   " : "", end);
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

// --heatmap: カメラからのレイで BVH をどれだけ調べたかを色にする
//   SAH や近い子優先の効果、「どこが重いか」（細い鎖が重なる所、蝶のふち など）が目で見える
//   参考: PBRT v4 7.3, Aila & Laine "Understanding the Efficiency of Ray Traversal on GPUs" (2009)
// 何を数えるか（--heatmap=名前 で選ぶ）
enum class HeatMetric {
    Nodes,    // 1本目のレイで箱の判定をしたノード数（既定。--heatmap / --heatmap=nodes）
    Tris,     // 1本目のレイで交差判定をした三角形の数（--heatmap=tris）
    Shadow,   // 1本目 + 当たった点からキー/リムへの影レイ2本のノード数の合計（--heatmap=shadow）
    Bloat,    // 1本目に当たった三角形の「箱のムダ」(AABB 表面積 ÷ 面積×2) の log2（--heatmap=bloat）
};

bool parse_heat_metric(const std::string& name, HeatMetric& m) {
    if (name == "nodes") m = HeatMetric::Nodes;
    else if (name == "tris") m = HeatMetric::Tris;
    else if (name == "shadow") m = HeatMetric::Shadow;
    else if (name == "bloat") m = HeatMetric::Bloat;
    else return false;
    return true;
}

int render_heatmap(const BVH& bvh, int W, int H, int SPP, bool ICON, HeatMetric metric, double fixed_scale,
                   const Vec3& cam_pos,
                   const Vec3& forward, const Vec3& right, const Vec3& up, double half_w, double half_h,
                   const std::string& out_path, double t_render) {
    int spp = std::max(1, SPP);
    // cost = 色にする値、nodes/tris/shadow = 表示用の内訳（1レイあたり）
    std::vector<double> cost((size_t)W * H, 0.0), node_cost((size_t)W * H, 0.0),
                        tri_cost((size_t)W * H, 0.0), shadow_cost((size_t)W * H, 0.0);
    const char* metric_name = metric == HeatMetric::Tris ? "tris" : metric == HeatMetric::Shadow ? "shadow"
                            : metric == HeatMetric::Bloat ? "bloat" : "nodes";
    std::vector<double> bloat_sum((size_t)W * H, 0.0);
    std::vector<int> bloat_n((size_t)W * H, 0);
    std::cout << "Heatmap[" << metric_name << "] " << W << "x" << H << " (" << spp << " rays/pixel)..." << std::endl;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int y = 0; y < H; ++y) {
        RNG rng(1337 + (uint64_t)y * 9973);
        for (int x = 0; x < W; ++x) {
            TraversalStats st, sh;   // st = 1本目、sh = 影レイ
            for (int s = 0; s < spp; ++s) {
                double u = ((x + rng.next()) / W * 2.0 - 1.0) * half_w;
                double v = ((1.0 - (y + rng.next()) / H) * 2.0 - 1.0) * half_h;
                Vec3 dir = (forward + right * u + up * v).normalize();
                HitRecord rec;
                bool hit = bvh.hit_counted({cam_pos, dir}, rec, st);
                if (metric == HeatMetric::Bloat && hit && rec.prim >= 0) {
                    size_t i = (size_t)y * W + x;
                    bloat_sum[i] += std::log2(std::max(1.0, triangle_bloat(bvh.tris[rec.prim])));
                    bloat_n[i]++;
                }
                if (metric == HeatMetric::Shadow && hit) {
                    // trace の拡散面と同じく、面の表側に少し浮かせた点からキー/リムの方向へ影レイを出す
                    Vec3 gn = dir.dot(rec.geo_normal) < 0 ? rec.geo_normal : -rec.geo_normal;
                    Vec3 p_off = rec.pos + gn * 1e-4;
                    bvh.occluded_counted({p_off, KEY_DIR}, sh);
                    bvh.occluded_counted({p_off, RIM_DIR}, sh);
                }
            }
            size_t i = (size_t)y * W + x;
            node_cost[i]   = (double)st.nodes / spp;
            tri_cost[i]    = (double)st.tris / spp;
            shadow_cost[i] = (double)sh.nodes / spp;
            cost[i] = metric == HeatMetric::Bloat ? (bloat_n[i] ? bloat_sum[i] / bloat_n[i] : 0.0)
                    : metric == HeatMetric::Tris ? tri_cost[i]
                    : metric == HeatMetric::Shadow ? node_cost[i] + shadow_cost[i] : node_cost[i];
        }
    }
    // 色の目盛り：一部の極端なピクセルに引っ張られないよう、上位 1% の値を「黄色」に合わせる
    std::vector<double> sorted = cost;
    size_t k = std::min(sorted.size() - 1, (size_t)(sorted.size() * 0.99));
    std::nth_element(sorted.begin(), sorted.begin() + k, sorted.end());
    double scale = std::max(1.0, sorted[k]);
    if (metric == HeatMetric::Bloat) scale = 6.0;   // 固定の目盛り: 紫 = 1倍、黄 = 64倍（2^6）以上
    else if (fixed_scale > 0) scale = fixed_scale;  // --heatmap-scale=N: 2枚の画像を同じ目盛りで比べたいとき
    double sum = 0, sum_n = 0, sum_t = 0, sum_s = 0, mx = 0;
    for (size_t i = 0; i < cost.size(); ++i) {
        sum += cost[i]; sum_n += node_cost[i]; sum_t += tri_cost[i]; sum_s += shadow_cost[i];
        mx = std::max(mx, cost[i]);
    }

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
    // 既定（nodes）の名前は従来どおり。ほかは -heatmap-tris / -heatmap-shadow
    std::string suffix = metric == HeatMetric::Nodes ? "-heatmap.png" : std::string("-heatmap-") + metric_name + ".png";
    std::string out_name = !out_path.empty() ? out_path
                         : std::string(stamp) + (ICON ? "-murasame-icon" : "-murasame") + suffix;
    if (!stbi_write_png(out_name.c_str(), W, H, 3, img.data(), W * 3)) {
        std::cerr << "PNG の書き出しに失敗しました: " << out_name << std::endl;
        return 1;
    }
    double n = (double)cost.size();
    if (metric == HeatMetric::Nodes) {
        std::printf("Heatmap: 1レイあたり ノード 平均 %.1f / 最大 %.1f、三角形 平均 %.1f（黄色 = %.0f ノード以上）\n",
                    sum / n, mx, sum_t / n, scale);
    } else if (metric == HeatMetric::Tris) {
        std::printf("Heatmap[tris]: 1レイあたり 三角形 平均 %.1f / 最大 %.1f、ノード 平均 %.1f（黄色 = %.0f 三角形以上）\n",
                    sum / n, mx, sum_n / n, scale);
    } else if (metric == HeatMetric::Bloat) {
        double bs = 0; int bn = 0;   // モデルに当たったピクセルだけで平均（背景は数えない）
        for (size_t i = 0; i < cost.size(); ++i) if (bloat_n[i]) { bs += cost[i]; ++bn; }
        double avg = bn ? bs / bn : 0.0;
        std::printf("Heatmap[bloat]: 当たった三角形の箱のムダ log2 平均 %.2f（%.1f 倍相当、モデルの上だけ）/ 黄色 = 64 倍以上\n",
                    avg, std::pow(2.0, avg));
    } else {
        std::printf("Heatmap[shadow]: 1ピクセルあたり ノード 平均 %.1f（1本目 %.1f + 影レイ2本 %.1f）/ 最大 %.1f（黄色 = %.0f ノード以上）\n",
                    sum / n, sum_n / n, sum_s / n, mx, scale);
    }
    std::cout << "Saved " << out_name << "! (" << omp_get_wtime() - t_render << " s)" << std::endl;
    return 0;
}

// ACES Filmic（Narkowicz 近似）トーンマッピング
double aces(double x) {
    const double a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return std::clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

int main(int argc, char** argv) {
    // 使い方: ./render [SPP] [幅] [高さ] [icon] [-o 出力ファイル名]
    //   例: ./render 256 800 1200        … 従来どおり全体（日時-murasame.png）
    //       ./render 512 1024 1024 icon  … SNSアイコン（日時-murasame-icon.png）
    //       ./render 64 512 512 icon -o test.png  … 出力ファイル名を指定（-o はどの位置に書いてもよい）
    //       ./render 4 512 512 icon --heatmap     … BVH 走査コストのヒートマップ（日時-murasame-icon-heatmap.png）
    //       ./render 4 512 512 icon --heatmap=tris   … 三角形の判定数で色付け（=shadow で影レイ込みのノード数）
    //       ./render 8 256 256 icon --bvh-stats      … BVH の質（SAH コスト・葉の大きさ・三角形の箱のムダ）を表示
    //       ./render 4 256 256 icon --heatmap=bloat  … 当たった三角形の「箱のムダ」を色にする
    //       ./render 4 256 256 icon --heatmap --heatmap-scale=130  … 黄色の値を固定（変更前後を同じ目盛りで比べる）
    //       ./render 64 512 512 icon --camera cameras/example.txt … カメラ（構図）を key=value のファイルで上書き
    //       （カメラ設定に aperture = 0.02 / focus = 0 を書くと被写界深度。cameras/dof.txt）
    //       ./render 64 512 512 icon --presplit      … 細長い三角形を箱ごと分けてから BVH を作る（=8 と同じ。--presplit=4 など）
    // -o などのオプションを先に取り除き、残りを従来どおり位置で解釈する（既存の引数の意味は変えない）
    std::string out_path;   // 空なら従来どおり日時から名前を作る
    bool HEATMAP = false;   // --heatmap: 色の代わりに「1本目のレイで BVH を何ノード調べたか」を描く（デバッグ用）
    HeatMetric heat_metric = HeatMetric::Nodes;   // --heatmap=tris / --heatmap=shadow で数えるものを変える
    std::string camera_path;   // --camera ファイル名: カメラ設定（key=value）で構図を上書き
    double heat_scale = 0.0;   // --heatmap-scale=N: 黄色にする値を固定（0 = 上位 1% に自動で合わせる）
    bool BVH_STATS = false; // --bvh-stats: BVH を作ったあとに統計を表示（描画はいつもどおり行う）
    double PRESPLIT = 0.0;  // --presplit[=しきい値]: 箱のムダがしきい値を超える細長い三角形を BVH 構築前に箱ごと分ける（0 = しない）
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
        } else if (a == "--camera") {
            if (i + 1 >= argc) {
                std::cerr << "--camera のあとに設定ファイル名を書いてください（例: --camera cameras/example.txt）" << std::endl;
                return 1;
            }
            camera_path = argv[++i];
        } else if (a == "--presplit") {
            PRESPLIT = 8.0;
        } else if (a.rfind("--presplit=", 0) == 0) {
            PRESPLIT = std::atof(a.c_str() + 11);
            if (PRESPLIT < 1.0) {
                std::cerr << "--presplit= のしきい値は 1 以上にしてください（例: --presplit=8）: " << a << std::endl;
                return 1;
            }
        } else if (a.rfind("--heatmap-scale=", 0) == 0) {
            heat_scale = std::atof(a.c_str() + 16);
        } else if (a == "--bvh-stats") {
            BVH_STATS = true;
        } else if (a.rfind("--heatmap=", 0) == 0) {
            HEATMAP = true;
            if (!parse_heat_metric(a.substr(10), heat_metric)) {
                std::cerr << "--heatmap= のあとは nodes / tris / shadow / bloat のどれかにしてください: " << a << std::endl;
                return 1;
            }
        } else {
            args.push_back(a);
        }
    }
    int SPP = args.size() > 0 ? std::atoi(args[0].c_str()) : 128;
    int W   = args.size() > 1 ? std::atoi(args[1].c_str()) : 800;
    int H   = args.size() > 2 ? std::atoi(args[2].c_str()) : 1200;
    bool ICON = args.size() > 3 && args[3] == "icon";
    // カメラ設定は重い読み込みの前に読んでおく（書き間違いにすぐ気づけるように）
    CamParams cp = ICON ? ICON_CAM : FULL_CAM;
    if (!camera_path.empty()) {
        if (!load_camera_file(camera_path, cp)) return 1;
        print_camera(cp);
    }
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
    bvh.build(std::move(tris), PRESPLIT);
    if (PRESPLIT > 0.0)
        std::cout << "Presplit (箱のムダ > " << PRESPLIT << "): " << bvh.num_input_tris << " triangles → "
                  << bvh.tris.size() << " refs" << std::endl;
    std::cout << "BVH: " << bvh.nodes.size() << " nodes, depth " << bvh.max_depth << ", built in "
              << (int)((omp_get_wtime() - t_build) * 1000) << " ms" << std::endl;
    if (bvh.max_depth >= BVH::STACK_SIZE) {
        std::cerr << "BVH が深すぎます（" << bvh.max_depth << "）。STACK_SIZE を増やしてください" << std::endl;
        return 1;
    }
    if (BVH_STATS) {
        std::vector<std::string> mat_names;
        for (const auto& m : obj_mats) mat_names.push_back(m.name);
        print_bvh_stats(bvh, mat_names);
    }
    double t_render = omp_get_wtime();

    // 指定の角度から、対象（蝶だけ or 全体）が画面に収まる距離にカメラを置く
    // （cp = カメラ設定。--camera があれば読み込み済み）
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
    // 薄レンズ：レンズの半径と、ピントの合う平面までの距離（forward 方向に測る）
    double obj_size = std::max(size.x, size.y);
    double lens_r = cp.aperture * obj_size;
    double focus_dist = std::max(1e-6, (center - cam_pos).dot(forward) + cp.focus * obj_size);
    if (lens_r > 0.0)
        std::printf("被写界深度: レンズ半径 %.4g、ピント距離 %.4g（カメラから構図の中心まで %.4g）\n",
                    lens_r, focus_dist, (center - cam_pos).dot(forward));

    std::vector<unsigned char> img((size_t)W * H * 3);

    if (HEATMAP) return render_heatmap(bvh, W, H, SPP, ICON, heat_metric, heat_scale, cam_pos, forward, right, up, half_w, half_h,
                                       out_path, t_render);

    std::cout << "Rendering " << W << "x" << H << " (" << SPP << " spp) with "
              << omp_get_max_threads() << " threads..." << std::endl;

    Progress progress(H);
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
                Ray cam_ray{cam_pos, dir};
                if (lens_r > 0.0) {
                    // 薄レンズ：ピントの平面上の点（ピンホールのレイが通る点）に、レンズ上のランダムな点から向かう
                    //   ピント面にある物はどのレンズ位置からでも同じ点に写る → くっきり、それ以外はぼける
                    //   （aperture = 0 のときは乱数を余分に使わないので、今までと同じ画像になる）
                    Vec3 focal_pt = cam_pos + (forward + right * u + up * v) * focus_dist;
                    double lx, ly;
                    concentric_disk(rng.next(), rng.next(), lx, ly);
                    Vec3 o = cam_pos + (right * lx + up * ly) * lens_r;
                    cam_ray = {o, (focal_pt - o).normalize()};
                }
                Vec3 c;
                if (ICON) {
                    // 1本目の交差をここで1回だけ求め、当たったらそのまま trace に渡す
                    // （以前は「当たったか」を調べたあと trace の中でもう一度同じレイを走査していた）
                    HitRecord probe;
                    if (!bvh.hit(cam_ray, probe)) continue;  // 背景は後で単色で塗る
                    ++hits;
                    c = trace(cam_ray, bvh, mats, rng, 10, &probe);
                } else {
                    c = trace(cam_ray, bvh, mats, rng, 10);
                }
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
        progress.row_done();
    }
    double t_traced = omp_get_wtime();

    // ---- 輪郭線（イラスト風）：オブジェクトが変わる所と、奥行きが大きく飛ぶ所に、手前側に線を引く ----
    if (OUTLINE) {
        std::vector<int> ids((size_t)W * H, -1);
        std::vector<double> depth((size_t)W * H, INF);
        std::vector<float> coc;   // 被写界深度のときだけ：ピクセルごとのぼけの半径（ピクセル単位）
        if (lens_r > 0.0) coc.assign((size_t)W * H, 0.0f);
        // ピント面での 1 ピクセルの大きさ（ぼけの半径をピクセルに直すのに使う）
        double px_at_focus = 2.0 * half_h * focus_dist / H;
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
                    if (lens_r > 0.0) {
                        // 錯乱円：奥行き z の点は、ピント面の上で 半径 lens_r·|z − f| / z の円にぼける（相似な三角形）
                        double z = rec.t * dir.dot(forward);
                        coc[(size_t)y * W + x] = (float)(lens_r * std::abs(z - focus_dist) / z / px_at_focus);
                    }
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
        // 被写界深度のとき：線も絵と同じだけぼかす（線だけくっきり残ると、ぼけた鎖の上に線が浮いて見える）
        //   「各ピクセルの線のインクを、そのピクセルの錯乱円の中に均等にばらまく」を、
        //   「周りのピクセルのうち、その錯乱円が自分に届くものを集める」形（scatter-as-gather）で計算する
        //   参考: PBRT v4 5.2.3（薄レンズ）, Potmesil & Chakravarty "A Lens and Aperture Camera Model" (1981)
        if (lens_r > 0.0) {
            constexpr int MAX_COC = 16;   // ぼけの半径の上限（ピクセル）。重くなりすぎないように
            std::vector<float> blurred((size_t)W * H, 0.0f);
            #pragma omp parallel for schedule(dynamic, 4)
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    double acc = 0.0;
                    for (int dy = -MAX_COC; dy <= MAX_COC; ++dy) {
                        int yy = y + dy;
                        if (yy < 0 || yy >= H) continue;
                        for (int dx = -MAX_COC; dx <= MAX_COC; ++dx) {
                            int xx = x + dx;
                            if (xx < 0 || xx >= W) continue;
                            size_t j = (size_t)yy * W + xx;
                            if (line[j] == 0.0f) continue;
                            double r = std::min((double)MAX_COC, std::max(0.5, (double)coc[j]));
                            if (dx * dx + dy * dy > r * r) continue;
                            acc += line[j] / (PI * std::max(1.0, r * r));   // 円の面積で割る → インクの総量は変わらない
                        }
                    }
                    blurred[(size_t)y * W + x] = (float)std::min(1.0, acc);
                }
            }
            line.swap(blurred);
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