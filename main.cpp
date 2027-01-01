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
    int rays = 0;        // 走査したレイの本数（--heatmap=path 用）
    int any_rays = 0;    // そのうち影レイ（any-hit）の本数
    int any_nodes = 0;   // 影レイで調べたノード数
    int lb_rays = 0;     // ライトバッファ（LIGHT_BUFFER）で答えた影レイの本数（BVH を走査しない）
    int lb_tris = 0;     // そのとき交差判定した三角形の数
    int lb_occ = 0;      // そのうち影だった本数
    int any_occ = 0;     // 影レイのうち、実際に何かにさえぎられた（影だった）本数
    int any_occ_nodes = 0;   // その「影だった」影レイで調べたノード数（残りは何にも当たらず光が届いた影レイ）
};

// --heatmap=path 用: nullptr でなければ、このスレッドの BVH::hit / occluded が全部ここに数える
//   trace の中の2本目以降のレイ（反射・屈折・影レイ・NEE・split の枝）まで、呼び出し側を書き換えずに数えるため。
//   通常の描画では nullptr のまま（走査1回につき分岐が1つ増えるだけ）
thread_local TraversalStats* g_trav_count = nullptr;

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
    //   構築は OpenMP で並列（2026-12-24）。分割は三角形ごと、木は「大きい部分木をタスクにする」形。
    //   どのスレッドが何を作っても、できる木の形（どこで分けるか）は1スレッドのときと同じ。
    //   変わるのはノードの番号の並びだけなので、描画結果はピクセル単位で同じになる
    void build(std::vector<Triangle>&& input_tris, double presplit = 0.0) {
        std::vector<Triangle> src = std::move(input_tris);
        num_input_tris = src.size();
        const int n_src = (int)src.size();
        // (1) 参照を作る。細長い三角形の分割は三角形ごとに独立なので並列に。
        //     結果は三角形ごとの置き場にためて、最後に三角形の順に並べる（スレッド数で参照の順番が変わらない）
        std::vector<std::vector<PrimRef>> split_out(n_src);
        std::vector<char> is_split(n_src, 0);
        if (presplit > 0.0) {
            #pragma omp parallel for schedule(dynamic, 256)
            for (int i = 0; i < n_src; ++i) {
                if (triangle_bloat(src[i]) > presplit) {
                    is_split[i] = 1;
                    split_reference(src[i], i, presplit, split_out[i]);
                }
            }
        }
        refs.clear();
        size_t total = 0;
        for (int i = 0; i < n_src; ++i) total += is_split[i] ? split_out[i].size() : 1;
        refs.reserve(total);
        for (int i = 0; i < n_src; ++i) {
            if (is_split[i]) refs.insert(refs.end(), split_out[i].begin(), split_out[i].end());
            else refs.push_back({triangle_box(src[i]), src[i].centroid(), i});
        }
        split_out.clear(); split_out.shrink_to_fit();
        // (2) 木を作る。ノードは「n 個の参照から作る二分木のノード数は 2n−1 以下」なので先に確保しておき、
        //     番号は atomic のカウンタで配る（push_back だと複数スレッドから同時に呼べない）
        nodes.assign(std::max<size_t>(1, refs.size() * 2), BVHNode());
        node_count.store(0);
        max_depth_atomic.store(0);
        #pragma omp parallel
        #pragma omp single
        build_recursive(0, (int)refs.size(), 1);
        nodes.resize(node_count.load());
        nodes.shrink_to_fit();
        max_depth = max_depth_atomic.load();
        // 葉が直接三角形を持つように並べ替える（走査は今までどおり tris[node.start + i] を見るだけ）
        tris.clear(); ref_tri.clear(); ref_box.clear();
        tris.reserve(refs.size());
        for (const auto& r : refs) { tris.push_back(src[r.tri]); ref_tri.push_back(r.tri); ref_box.push_back(r.box); }
        refs.clear(); refs.shrink_to_fit();
    }

    // 一番手前の交差を探す
    bool hit(const Ray& r, HitRecord& rec) const {
        if (g_trav_count) return traverse<true>(r, rec, false, g_trav_count);   // --heatmap=path のときだけ
        return traverse<false>(r, rec, false, nullptr);
    }
    // 何かに当たるかだけ知りたい（影の判定）。最初に見つかった時点で終わる
    bool occluded(const Ray& r) const {
        HitRecord tmp;
        if (g_trav_count) return traverse<true>(r, tmp, true, g_trav_count);
        return traverse<false>(r, tmp, true, nullptr);
    }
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
    std::atomic<int> node_count{0};          // 構築中: 次に配るノード番号
    std::atomic<int> max_depth_atomic{0};    // 構築中: いちばん深い所（複数スレッドから更新する）
    static constexpr int TASK_MIN_REFS = 4096;   // これより小さい部分木はタスクにせず、そのスレッドで続けて作る

    // 三角形を「箱のいちばん長い軸の真ん中」で切っていき、切り口ごとのぴったりした箱を参照として登録する
    //   斜めに長さ L・幅 w の針のような三角形なら、半分に切るたびに長さが半分 → 箱のムダもほぼ半分になる
    //   参考: Ernst & Greiner "Early Split Clipping for Bounding Volume Hierarchies" (2007)
    void split_reference(const Triangle& t, int tri_index, double max_bloat, std::vector<PrimRef>& out) const {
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
                out.push_back({b, (b.bmin + b.bmax) * 0.5, tri_index});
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
        int md = max_depth_atomic.load(std::memory_order_relaxed);
        while (depth > md && !max_depth_atomic.compare_exchange_weak(md, depth, std::memory_order_relaxed)) {}
        int node_idx = node_count.fetch_add(1, std::memory_order_relaxed);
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
        int l, r;
        if (count >= TASK_MIN_REFS) {
            // 左の部分木は別のスレッドに任せ（タスク）、右は自分で作る。両方できるまで待つ
            #pragma omp task shared(l) firstprivate(start, mid, depth)
            l = build_recursive(start, mid, depth + 1);
            r = build_recursive(mid, end, depth + 1);
            #pragma omp taskwait
        } else {
            l = build_recursive(start, mid, depth + 1);
            r = build_recursive(mid, end, depth + 1);
        }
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
        int nodes0 = 0;
        if constexpr (COUNT) { st->rays++; st->any_rays += any_hit; nodes0 = st->nodes; }
        while (sp > 0) {
            const BVHNode& node = nodes[stack[--sp]];
            if constexpr (COUNT) { st->nodes++; st->any_nodes += any_hit; }
            if (!hit_box(node.box, r.o, inv, 1e-6, rec.t)) continue;
            if (node.count > 0) {
                if constexpr (COUNT) st->tris += node.count;
                for (int i = 0; i < node.count; ++i) {
                    if (intersect_triangle(r, tris[node.start + i], rec.t, rec)) {
                        rec.prim = node.start + i;
                        found = true;
                        if (any_hit) { if constexpr (COUNT) { st->any_occ++; st->any_occ_nodes += st->nodes - nodes0; } return true; }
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

// ピクセルの左上を 0 とした、サンプル位置のずれ（px）。[0,1) の数 u を1軸につき1個だけ使う
double pixel_jitter(double u) {
    if constexpr (PIXEL_FILTER == 0) return u;                       // 従来どおり（出力も完全一致）
    if constexpr (PIXEL_FILTER == 1)                                 // 三角形は逆関数が式で書ける
        return 0.5 + (u < 0.5 ? std::sqrt(2 * u) - 1 : 1 - std::sqrt(2 - 2 * u));
    static const FilterTable table;
    return 0.5 + table.sample(u);
}

// ===== ピクセル内のサンプル位置の並べ方（-DMURASAME_SAMPLER=0/1/2 で切り替え）=====
//   0 = 独立な乱数（PCG32。従来どおり）【既定】
//   1 = R2 列（Roberts 2018、黄金比の 2 次元版）+ ピクセルごとのランダムなずらし（Cranley–Patterson 回転）
//   2 = Sobol 列の最初の 2 次元 + Owen スクランブル（Burley 2020 のハッシュ版、PBRT v4 の ZSobol/PaddedSobol と同系）
// 低差異列は「s 番目のサンプルがどこに来るか」が前もって決まっていて、点どうしが重ならず均等に散らばる。
// 輪郭（背景との境目・部品の境目）のように「ピクセルの中で値が段差になる」所では、
// 誤差が 1/√N より速く（Sobol + Owen なら滑らかな所で ~N^-1.5、段差で ~N^-0.75）減る。
// 今日はピクセル内の位置（2次元）だけ。レンズ（被写界深度）と反射の方向は従来どおり乱数。
#ifndef MURASAME_SAMPLER
#define MURASAME_SAMPLER 0
#endif
constexpr int SAMPLER = MURASAME_SAMPLER;
static_assert(SAMPLER >= 0 && SAMPLER <= 2, "MURASAME_SAMPLER は 0〜2");

inline uint32_t reverse_bits32(uint32_t x) {
    x = ((x >> 1) & 0x55555555u) | ((x & 0x55555555u) << 1);
    x = ((x >> 2) & 0x33333333u) | ((x & 0x33333333u) << 2);
    x = ((x >> 4) & 0x0f0f0f0fu) | ((x & 0x0f0f0f0fu) << 4);
    x = ((x >> 8) & 0x00ff00ffu) | ((x & 0x00ff00ffu) << 8);
    return (x >> 16) | (x << 16);
}
// Laine–Karras 型の置換（Burley 2020 の改良定数）。下位ビットが上位ビットにだけ影響する
// → ビットを反転してから使うと「上位ビットが下位ビットをかき混ぜる」= Owen スクランブル（入れ子の一様な置換）になる
inline uint32_t lk_permute(uint32_t x, uint32_t seed) {
    x += seed;
    x ^= x * 0x6c50b47cu;
    x ^= x * 0xb82f1e52u;
    x ^= x * 0xc7afe638u;
    x ^= x * 0x8d22f6e6u;
    return x;
}
inline uint32_t owen_scramble(uint32_t x, uint32_t seed) {
    return reverse_bits32(lk_permute(reverse_bits32(x), seed));
}
// Sobol 列の 1 次元目（= van der Corput 列、ビットの反転）と 2 次元目（生成行列はパスカルの三角形 mod 2）
inline uint32_t sobol_dim0(uint32_t i) { return reverse_bits32(i); }
inline uint32_t sobol_dim1(uint32_t i) {
    uint32_t r = 0;
    for (uint32_t v = 1u << 31; i; i >>= 1, v ^= v >> 1)
        if (i & 1) r ^= v;
    return r;
}

// ピクセル (x, y) の s 番目のサンプルのピクセル内の位置 (u1, u2) ∈ [0,1)²
struct PixelSampler {
    uint32_t seed = 0;
    double rot1 = 0, rot2 = 0;   // R2 用のずらし
    PixelSampler(int x, int y) {
        uint64_t key = ((uint64_t)(uint32_t)y << 32) | (uint32_t)x;
        uint64_t h = splitmix64(key ^ 0x5eed5a3b1e5ULL);   // 経路の乱数（RNG::for_pixel）とは別のハッシュ
        seed = (uint32_t)h;
        rot1 = (uint32_t)(h >> 32) * 0x1p-32;
        rot2 = (uint32_t)splitmix64(h) * 0x1p-32;
    }
    void get(int s, double& u1, double& u2) const {
        if constexpr (SAMPLER == 1) {
            // R2: α = (1/g, 1/g²)、g は x³ = x + 1 の実数解（プラスチック数）
            constexpr double g = 1.32471795724474602596;
            constexpr double a1 = 1.0 / g, a2 = 1.0 / (g * g);
            u1 = rot1 + a1 * (s + 1); u1 -= std::floor(u1);
            u2 = rot2 + a2 * (s + 1); u2 -= std::floor(u2);
        } else {
            // サンプルの順番もピクセルごとにかき混ぜる（Burley 2020 の shuffled index）。
            // 2 のべき乗の SPP なら、どの順番でも全部使えば同じ点の集合になる
            uint32_t idx = owen_scramble((uint32_t)s, seed);
            uint32_t a = owen_scramble(sobol_dim0(idx), lk_permute(seed, 0x9e3779b9u));
            uint32_t b = owen_scramble(sobol_dim1(idx), lk_permute(seed, 0x7f4a7c15u));
            u1 = a * 0x1p-32;
            u2 = b * 0x1p-32;
        }
    }
    // レンズ上の位置（被写界深度、2次元）。SAMPLER = 2 のときだけ使う（2026-12-26）
    //   「Padded Sobol」（PBRT v4 8.7.3 の PaddedSobolSampler と同じ考え方）:
    //   ピクセル内の位置と同じ (0,2)-列を使うが、サンプルの順番のかき混ぜ（shuffle）とスクランブルの種を別にする。
    //   順番を別にしないと、s 番目のピクセル位置と s 番目のレンズ位置が同じ形に並んでしまい
    //   （例: ピクセルの左上を通るレイはいつもレンズの左上から）、4 次元の中で偏った「縞」になる。
    //   順番だけ独立にかき混ぜれば、2 次元ずつはそれぞれ (0,m,2)-ネットのまま、2 組のあいだは乱数のように無相関になる。
    void lens(int s, double& u1, double& u2) const {
        const uint32_t ls = lk_permute(seed, 0x1e35a7bdu);   // レンズ用の種（ピクセル位置の種から作る）
        uint32_t idx = owen_scramble((uint32_t)s, ls);
        uint32_t a = owen_scramble(sobol_dim0(idx), lk_permute(ls, 0x9e3779b9u));
        uint32_t b = owen_scramble(sobol_dim1(idx), lk_permute(ls, 0x7f4a7c15u));
        u1 = a * 0x1p-32;
        u2 = b * 0x1p-32;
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
// 塗膜（クリアコート）の層を選ぶ確率の下限 q_min（写実モードだけ。make ILLUST=0 COAT_QMIN=0.75 など）
//   塗膜が光を返す割合 P = F(wo·m) × clearcoat は正面で 4% ほどしかないが、塗膜で反射した光は
//   キーライトの山に当たると下の色の何十倍も明るい（12-27 の --path-stats: サンプルの 3% が E[l²] の 95%）。
//   そこで塗膜を q = clamp(P, q_min, 0.9) の確率で選び、重みを P/q（塗膜）・(1−P)/(1−q)（下の色）で割り戻す。
//   期待値は変わらず（重点サンプリング）、まれで明るいサンプルが「よく来て暗め」になるので分散が減る。
//   0.5【既定】は 12-28 に 0.1 / 0.25 / 0.5 / 0.75 を比べて決めた（0.75 はこの構図では少し良いが、下の色の重みが 4 倍になるので控えめに）。
//   0 で従来どおり q = P（重み 1、出力は 2026-12-27 の main とピクセル単位で完全一致）
#ifndef MURASAME_COAT_QMIN
#define MURASAME_COAT_QMIN 0.5
#endif
constexpr double COAT_QMIN = MURASAME_COAT_QMIN;
// 塗膜の層の「二択」をやめて両方を追う（splitting、写実モードだけ。make ILLUST=0 COAT_SPLIT=1）【既定は 0 = 従来どおり】
//   COAT_QMIN で白い粒は減ったが、残りの分散の主役は「塗膜か下の色か」を q = 0.5 で選ぶ1回の当たり外れ
//   （2026-12-29 の日誌）。カメラから最初に当たった面（depth 0）だけ、塗膜で反射した光線を別の道として
//   最後まで追い（重み P·G2/G1）、下の色の層も重み (1 − P) で続ける。どちらかを選ぶ乱数が要らないので、
//   その1次元の分散がまるごと消える（PBRT v4 14.3 の LayeredBxDF が層を「両方評価」するのと同じ考え方。
//   経路を枝分かれさせるのは Arvo & Kirk 1990 の splitting）。2段目より先では分けない（枝が倍々に増えるので）。
//   0 のときは乱数の使い方も変えないので、出力は 2026-12-29 の main とピクセル単位で完全一致
#ifndef MURASAME_COAT_SPLIT
#define MURASAME_COAT_SPLIT 0
#endif
constexpr bool COAT_SPLIT = MURASAME_COAT_SPLIT != 0;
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

// ===== 塗膜の反射でキー/リムの山を直接狙う（NEE + MIS、写実モードだけ） =====
//   キー/リムは「点」ではなく pow(cos, 24)・pow(cos, 8) のなめらかな山なので、山の形どおりに方向を引ける：
//     pdf_L(ω) = (e + 1)/(2π) · cos^e(ω, 軸)   →   L(ω)/pdf_L(ω) = 強さ × 2π/(e + 1)（いつも同じ数）
//   塗膜に当たるたびに、(1) 山から方向を1本引いて塗膜の BRDF を掛けて影レイで足す（光源サンプリング）、
//   (2) これまでどおり塗膜の VNDF で反射させて空に抜けたら山を足す（BSDF サンプリング）、の両方をして、
//   それぞれをバランス・ヒューリスティック w = p/(p_L + p_B) で重み付けする（MIS, Veach 1997 第9章）。
//   重みの和はどの方向でも 1 なので期待値は変わらず、「キーの山が小さくて BSDF ではめったに当たらない」所は
//   光源側が、「塗膜がつるつるで山より鋭い」所は BSDF 側が受け持つ。参考: PBRT v4 13.4「Direct Lighting」
//   make ILLUST=0 COAT_NEE=1 で有効。【既定は 0 = 従来どおり】（乱数の使い方も変えないので、出力は 2026-12-28 の main と完全一致）
//   既定をオフにした理由（2026-12-29 の計測）: 今の蝶の塗膜は roughness 0.12〜0.15（α ≒ 0.02）で、キーの山
//   （幅 ≒ 1/√24 rad）よりずっと鋭い → MIS の重みはほぼ BSDF 側に行き、影レイ 2 本ぶん（描画 +60%）のわりに
//   RMSE は 2〜5% しか減らない。塗膜を粗く（roughness 0.5）すると同じ SPP で RMSE が約 4 割減り、時間あたりでも得になる
#ifndef MURASAME_COAT_NEE
#define MURASAME_COAT_NEE 0
#endif
constexpr bool COAT_NEE = MURASAME_COAT_NEE != 0;
// MIS の重みの形（COAT_NEE のときだけ使う。make ILLUST=0 COAT_NEE=1 COAT_MIS_BETA=2）
//   w_i = p_i^β / Σ_j p_j^β。β = 1 がバランス・ヒューリスティック【既定 = 従来どおり】、β = 2 がパワー・ヒューリスティック
//   バランスは「どの手法の分散も、一番良い手法 + (1/2)·μ² より悪くならない」（Veach 1997 定理 9.2、1 サンプルずつの場合）。
//   ところが COAT_SPLIT で BSDF 側がほぼ分散ゼロになると、その μ²/2 の「おまけ」のほうが主役になり、NEE を足すと逆に悪くなる
//   （2026-12-30 の 8spp で 3.9 → 5.7）。パワーは p の大きい側にさらに重みを寄せ、まれに当たる光源サンプルの寄与を小さくする
//   ので、片方の手法がとても良いときに強い（Veach 1997 9.2.3、PBRT v4 2.2.3 の PowerHeuristic、β = 2 が定番）
#ifndef MURASAME_COAT_MIS_BETA
#define MURASAME_COAT_MIS_BETA 1
#endif
constexpr int COAT_MIS_BETA = MURASAME_COAT_MIS_BETA;
static_assert(COAT_MIS_BETA == 1 || COAT_MIS_BETA == 2, "COAT_MIS_BETA は 1（バランス）か 2（パワー）");
// 光源サンプリングの自動切り替え（COAT_NEE のときだけ。make ILLUST=0 COAT_NEE=1 COAT_NEE_RATIO=0.5）
//   r = 塗膜の反射の山の幅 ÷ ライトの山の幅 ≒ 2α ÷ (1/√e) = 2α√e（GGX の反射の広がりは微小面の広がり α の約 2 倍）
//   r < COAT_NEE_RATIO のライトは、影レイを撃たず BSDF サンプリングだけにする（MIS の相手がいないので重みは 1）。
//   2026-12-31 の調査: 今の蝶（α ≒ 0.015〜0.023）では r ≒ 0.14〜0.22（キー）/ 0.08〜0.13（リム）。山の外れ（GGX の裾）で
//   光源サンプルが D ∝ 1/θ⁴ の急な坂を「当てずっぽう」で拾うので、NEE だけの寄与は分散がとても大きい。
//   BSDF 側がほぼ完璧な COAT_SPLIT のときは、それを混ぜるだけで損をしていた。【既定 0 = 切り替えない（従来どおり）】
#ifndef MURASAME_COAT_NEE_RATIO
#define MURASAME_COAT_NEE_RATIO 0.0
#endif
constexpr double COAT_NEE_RATIO = MURASAME_COAT_NEE_RATIO;
inline bool coat_nee_on(double alpha, double e) {
    return COAT_NEE_RATIO <= 0.0 || 2.0 * alpha * std::sqrt(e) >= COAT_NEE_RATIO;
}
// 手法 a の MIS の重み（もう一方の手法の pdf が b）
inline double mis_weight(double a, double b) {
    if constexpr (COAT_MIS_BETA == 2) { a *= a; b *= b; }
    return a / (a + b);
}
struct LobeLight { Vec3 axis; double e; Vec3 radiance; };   // 山の軸・鋭さ（cos の指数）・色 × 強さ
inline LobeLight key_light() { return {KEY_DIR, 24.0, Vec3(1.0, 0.96, 0.90) * ENV_KEY}; }
inline LobeLight rim_light() { return {RIM_DIR, 8.0, Vec3(0.85, 0.90, 1.0) * ENV_RIM}; }
inline double lobe_pdf(const LobeLight& L, const Vec3& d) {
    double c = d.dot(L.axis);
    return c > 0.0 ? (L.e + 1.0) / (2.0 * PI) * std::pow(c, L.e) : 0.0;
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

// GGX の法線分布 D(m)（等方、cos_m = m と法線の余弦）
inline double ggx_D(double cos_m, double alpha) {
    if (cos_m <= 0.0) return 0.0;
    double a2 = alpha * alpha;
    double d = cos_m * cos_m * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

// 山（LobeLight）の軸のまわりに、pdf ∝ cos^e で方向を1つ引く（Phong の山のサンプリング）
inline Vec3 sample_lobe(const LobeLight& L, double u1, double u2) {
    double c = std::pow(u1, 1.0 / (L.e + 1.0));
    double s = std::sqrt(std::max(0.0, 1.0 - c * c)), phi = 2.0 * PI * u2;
    Vec3 t, b;
    onb(L.axis, t, b);
    return (t * (s * std::cos(phi)) + b * (s * std::sin(phi)) + L.axis * c).normalize();
}

// 塗膜の層を「方向 wo から見て wi へ返す」量（局所座標、z が法線）
//   fcos = f(wo, wi)·cos θi = P(h) · D(h) · G2(wo, wi) / (4 cos θo)   （P = F(wo·h) × clearcoat）
//   pdf  = trace の塗膜の枝がこの wi を引く確率密度 = q(h) · G1(wo) · D(h) / (4 cos θo)
//          （塗膜を q の確率で選ぶ × VNDF の pdf × 反射のヤコビアン 1/(4 wo·h)）
struct CoatEval { double fcos = 0.0, pdf = 0.0; };
inline double coat_q(double P) { return COAT_QMIN > 0.0 ? std::clamp(P, COAT_QMIN, 0.9) : P; }
//   split = true … 塗膜を「選ぶ」のではなく必ず追う（COAT_SPLIT）ので q = 1
inline CoatEval coat_eval(const Vec3& wo, const Vec3& wi, double alpha, double clearcoat, bool split = false) {
    CoatEval ce;
    if (wo.z <= 0.0 || wi.z <= 0.0) return ce;
    Vec3 h = (wo + wi).normalize();
    double D = ggx_D(h.z, alpha);
    if (D <= 0.0) return ce;
    double lo = smith_lambda(wo, alpha), li = smith_lambda(wi, alpha);
    double P = fresnel_dielectric(wo.dot(h), CLEARCOAT_IOR) * clearcoat;
    ce.fcos = P * D / (4.0 * wo.z * (1.0 + lo + li));
    ce.pdf  = (split ? 1.0 : coat_q(P)) * D / (4.0 * wo.z * (1.0 + lo));
    return ce;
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

// ライトバッファ（既定 1 = 使う。make LIGHT_BUFFER=0 で従来の「毎回 BVH を走査」）
//   キー/リムの影レイは、どの点から撃っても方向がいつも同じ（KEY_DIR / RIM_DIR。平行光と同じ）。
//   そこで光の方向に垂直な平面に全部の三角形を投影し、その平面を細かいマス目に分けて、
//   「マスごとに、そこに影を落としうる三角形の一覧」を先に作っておく（光の向きの奥行きの大きい順に並べる）。
//   影レイは、始点を投影したマス1つの一覧だけを調べればよい。しかも始点より光の側（奥行きが大きい）の
//   三角形だけが当たりうるので、並びの途中で打ち切れる。
//   2027-01-02 の計測: 影レイの 99.7% は何にも当たらない（光が届く）のに、BVH では1本あたり約 93 ノードを
//   調べていた。「何にも当たらない」ことを確かめるのが一番重い ── BVH は空間をたどって確かめるしかないが、
//   ライトバッファは「このマスの上には、始点より光の側に三角形が k 個しかない」と一覧で分かる。
//   登録は保守的（少しでも重なりうるマスには入れる）、判定は BVH と同じ intersect_triangle なので、
//   影かどうかの答えは BVH と同じ → 画像はピクセル単位で変わらない。
//   参考: Haines & Greenberg 1986「The Light Buffer: A Shadow-Testing Accelerator」(IEEE CG&A)、
//         PBRT v4 には無いが、考え方はシャドウマップ（Williams 1978）を「一覧 + 正確な交差判定」にしたもの
#ifndef MURASAME_LIGHT_BUFFER
#define MURASAME_LIGHT_BUFFER 1
#endif
constexpr bool LIGHT_BUFFER = MURASAME_LIGHT_BUFFER != 0;

struct LightBuffer {
    Vec3 L, U, V;                 // 光の方向と、それに垂直な平面の軸
    double u0 = 0, v0 = 0, inv_cell = 0, eps = 0;
    int gu = 0, gv = 0;           // マスの数（横・縦）
    std::vector<int> start;       // マス c の一覧は idx[start[c] .. start[c+1])
    std::vector<int> idx;         // bvh.tris の添字（マスの中で奥行きの大きい順）
    std::vector<double> dmax;     // その三角形の、光の向きの奥行きの最大値（打ち切りに使う）
    bool ready() const { return gu > 0; }

    void build(const BVH& bvh, const Vec3& dir, int res) {
        L = dir;
        onb(L, U, V);
        // --presplit では同じ三角形が複数の葉に入っているので、1回だけ登録する
        std::vector<int> uniq;
        {
            std::vector<char> seen(bvh.num_input_tris, 0);
            for (int i = 0; i < (int)bvh.tris.size(); ++i) {
                int t = bvh.ref_tri.empty() ? i : bvh.ref_tri[i];
                if (!seen[t]) { seen[t] = 1; uniq.push_back(i); }
            }
        }
        const int n = (int)uniq.size();
        std::vector<double> pu(3 * (size_t)n), pv(3 * (size_t)n), dm(n);
        double umin = INF, umax = -INF, vmin = INF, vmax = -INF;
        for (int k = 0; k < n; ++k) {
            const Triangle& t = bvh.tris[uniq[k]];
            const Vec3* vs[3] = {&t.v0, &t.v1, &t.v2};
            double d = -INF;
            for (int j = 0; j < 3; ++j) {
                double a = vs[j]->dot(U), b = vs[j]->dot(V);
                pu[3 * k + j] = a; pv[3 * k + j] = b;
                umin = std::min(umin, a); umax = std::max(umax, a);
                vmin = std::min(vmin, b); vmax = std::max(vmax, b);
                d = std::max(d, vs[j]->dot(L));
            }
            dm[k] = d;
        }
        if (n == 0) return;
        double ext = std::max(umax - umin, vmax - vmin);
        eps = 1e-6 * std::max(ext, 1e-12);   // 丸め誤差のぶんの余白（登録は必ず広めに）
        double cell = std::max(ext, 1e-12) / res;
        inv_cell = 1.0 / cell;
        u0 = umin - 2 * eps; v0 = vmin - 2 * eps;
        gu = std::max(1, (int)std::ceil((umax - u0 + 2 * eps) * inv_cell));
        gv = std::max(1, (int)std::ceil((vmax - v0 + 2 * eps) * inv_cell));
        // 三角形ごとに、重なるマスを数える → 置き場を確保 → 書き込む（2回同じ判定をする）
        auto for_cells = [&](int k, auto&& f) {
            const double* a = &pu[3 * k]; const double* b = &pv[3 * k];
            double lo_u = std::min({a[0], a[1], a[2]}) - eps, hi_u = std::max({a[0], a[1], a[2]}) + eps;
            double lo_v = std::min({b[0], b[1], b[2]}) - eps, hi_v = std::max({b[0], b[1], b[2]}) + eps;
            int x0 = std::max(0, (int)std::floor((lo_u - u0) * inv_cell)), x1 = std::min(gu - 1, (int)std::floor((hi_u - u0) * inv_cell));
            int y0 = std::max(0, (int)std::floor((lo_v - v0) * inv_cell)), y1 = std::min(gv - 1, (int)std::floor((hi_v - v0) * inv_cell));
            // 辺ごとの分離軸（2次元の三角形とマスの長方形の SAT）。投影が潰れた三角形は箱だけで判定（保守的）
            double area2 = (a[1] - a[0]) * (b[2] - b[0]) - (a[2] - a[0]) * (b[1] - b[0]);
            bool use_edges = std::abs(area2) > 1e-14 * ext * ext;
            double s = area2 > 0 ? 1.0 : -1.0;
            for (int y = y0; y <= y1; ++y)
                for (int x = x0; x <= x1; ++x) {
                    if (use_edges) {
                        double cu0 = u0 + x * cell - eps, cu1 = u0 + (x + 1) * cell + eps;
                        double cv0 = v0 + y * cell - eps, cv1 = v0 + (y + 1) * cell + eps;
                        bool sep = false;
                        for (int e = 0; e < 3 && !sep; ++e) {
                            int e1 = (e + 1) % 3;
                            // 内側を向いた辺の法線 (nu, nv)。マスの4隅がどれも外側なら重ならない
                            double nu = -(b[e1] - b[e]) * s, nv = (a[e1] - a[e]) * s;
                            double best = std::max({nu * (cu0 - a[e]) + nv * (cv0 - b[e]), nu * (cu1 - a[e]) + nv * (cv0 - b[e]),
                                                    nu * (cu0 - a[e]) + nv * (cv1 - b[e]), nu * (cu1 - a[e]) + nv * (cv1 - b[e])});
                            if (best < -eps * (std::abs(nu) + std::abs(nv))) sep = true;
                        }
                        if (sep) continue;
                    }
                    f(y * gu + x);
                }
        };
        std::vector<int> cnt((size_t)gu * gv + 1, 0);
        for (int k = 0; k < n; ++k) for_cells(k, [&](int c) { cnt[c]++; });
        start.assign((size_t)gu * gv + 1, 0);
        for (size_t c = 0; c < (size_t)gu * gv; ++c) start[c + 1] = start[c] + cnt[c];
        idx.assign(start.back(), 0);
        std::vector<int> fill(start.begin(), start.end() - 1);
        for (int k = 0; k < n; ++k) for_cells(k, [&](int c) { idx[fill[c]++] = k; });
        // マスの中を奥行きの大きい順に（光に近い順。始点より奥の三角形は当たらないので途中で打ち切れる）
        #pragma omp parallel for schedule(dynamic, 64)
        for (int c = 0; c < gu * gv; ++c)
            std::sort(idx.begin() + start[c], idx.begin() + start[c + 1], [&](int p, int q) { return dm[p] > dm[q]; });
        dmax.resize(idx.size());
        for (size_t i = 0; i < idx.size(); ++i) { dmax[i] = dm[idx[i]]; idx[i] = uniq[idx[i]]; }
    }

    // BVH::occluded と同じ答え（r.d は L そのもの）
    bool occluded(const BVH& bvh, const Ray& r) const {
        if (g_trav_count) { g_trav_count->rays++; g_trav_count->any_rays++; g_trav_count->lb_rays++; }
        double x = (r.o.dot(U) - u0) * inv_cell, y = (r.o.dot(V) - v0) * inv_cell;
        if (!(x >= 0 && y >= 0 && x < gu && y < gv)) return false;   // 投影がどの三角形の外 → 何にも当たらない
        int c = (int)y * gu + (int)x;
        // 当たるなら交点の奥行きは 始点の奥行き + t（t > 1e-6）。それより手前（小さい）の三角形は当たらない
        double d0 = r.o.dot(L) - eps;
        HitRecord tmp;
        for (int i = start[c]; i < start[c + 1]; ++i) {
            if (dmax[i] <= d0) break;
            if (g_trav_count) g_trav_count->lb_tris++;
            if (intersect_triangle(r, bvh.tris[idx[i]], INF, tmp)) {
                if (g_trav_count) g_trav_count->lb_occ++;
                return true;
            }
        }
        return false;
    }
};
LightBuffer g_lb_key, g_lb_rim;   // main で BVH を作ったあとに作る
#ifndef MURASAME_LIGHT_BUFFER_RES
#define MURASAME_LIGHT_BUFFER_RES 512
#endif
constexpr int LIGHT_BUFFER_RES = MURASAME_LIGHT_BUFFER_RES;   // マスの数（長い辺）。多いほど1マスの三角形が減るが、作る時間とメモリが増える

// 光源の方向に何もなければ true（影の判定）
bool visible(const BVH& bvh, const Vec3& p, const Vec3& dir) {
    if constexpr (LIGHT_BUFFER) {
        // 呼び出し側が KEY_DIR / RIM_DIR そのもの（同じ変数）を渡したときだけ使う（NEE のように方向が毎回違う影レイは BVH）
        if (&dir == &KEY_DIR && g_lb_key.ready()) return !g_lb_key.occluded(bvh, {p, dir});
        if (&dir == &RIM_DIR && g_lb_rim.ready()) return !g_lb_rim.occluded(bvh, {p, dir});
    }
    return !bvh.occluded({p, dir});
}

// --path-stats 用: 1 サンプルの明るさを「1回目にどの層へ進んだか」と「光がどこから来たか」に分けて記録する
//   lobe … カメラから最初に当たった面で選ばれた層（下の LOBE_*）
//   src  … 足された光の出どころ（下の SRC_*）。合計は trace の戻り値と同じ
enum { LOBE_TRANS = 0, LOBE_METAL, LOBE_COAT, LOBE_DIFFUSE, LOBE_NONE, LOBE_COUNT };
enum { SRC_NEE = 0, SRC_COAT_NEE, SRC_SPEC_LIGHT, SRC_SPEC_SKY, SRC_DIFF_SKY, SRC_PAINT, SRC_COUNT };
struct PathTally {
    int lobe = LOBE_NONE;
    int mat = -1;   // カメラから最初に当たった面のマテリアル（-1 = 背景）
    Vec3 src[SRC_COUNT];
};

inline double luminance(const Vec3& c);   // 下で定義

// --path-stats の集計（スレッドごとに足してから最後にまとめる）
//   明るさ l = 1 サンプルの輝度（ホタル抑制のあと、露出の前）。
//   E[l] の内訳 = 「画像の明るさにどれだけ効いているか」、E[l²] の内訳 = 「ノイズ（分散）にどれだけ効いているか」。
//   分散 = E[l²] − E[l]² なので、まれでとても明るいサンプルは E[l] には少ししか効かなくても E[l²] を独り占めする
struct PathStats {
    struct Acc { double n = 0, sum = 0, sq = 0, bright = 0; };
    std::vector<Acc> by_mat_lobe;   // [mat * LOBE_COUNT + lobe]
    Acc by_src[SRC_COUNT];
    double n_all = 0, sum_all = 0, sq_all = 0, clamped = 0;
    int n_mats = 0;
    explicit PathStats(int nm = 0) : by_mat_lobe((size_t)(nm + 1) * LOBE_COUNT), n_mats(nm) {}
    static constexpr double BRIGHT = 4.0;   // 「とても明るい」の目安（露出前の輝度。白い紙 ≒ 0.6〜0.8）
    void add(const PathTally& t, double scale) {
        double l = 0;
        double ls[SRC_COUNT];
        for (int k = 0; k < SRC_COUNT; ++k) { ls[k] = luminance(t.src[k]) * scale; l += ls[k]; }
        int m = t.mat < 0 || t.mat >= n_mats ? n_mats : t.mat;
        Acc& a = by_mat_lobe[(size_t)m * LOBE_COUNT + t.lobe];
        a.n += 1; a.sum += l; a.sq += l * l; a.bright += l > BRIGHT;
        for (int k = 0; k < SRC_COUNT; ++k) {
            by_src[k].n += ls[k] != 0.0;
            by_src[k].sum += ls[k];
            by_src[k].sq += ls[k] * l;   // E[l²] = Σ_k E[l_k · l] と分ける（内訳の合計がちょうど E[l²] になる）
            by_src[k].bright += l > BRIGHT && ls[k] > 0.5 * l;
        }
        n_all += 1; sum_all += l; sq_all += l * l; clamped += scale < 1.0;
    }
    void merge(const PathStats& o) {
        for (size_t i = 0; i < by_mat_lobe.size(); ++i) {
            by_mat_lobe[i].n += o.by_mat_lobe[i].n; by_mat_lobe[i].sum += o.by_mat_lobe[i].sum;
            by_mat_lobe[i].sq += o.by_mat_lobe[i].sq; by_mat_lobe[i].bright += o.by_mat_lobe[i].bright;
        }
        for (int k = 0; k < SRC_COUNT; ++k) {
            by_src[k].n += o.by_src[k].n; by_src[k].sum += o.by_src[k].sum;
            by_src[k].sq += o.by_src[k].sq; by_src[k].bright += o.by_src[k].bright;
        }
        n_all += o.n_all; sum_all += o.sum_all; sq_all += o.sq_all; clamped += o.clamped;
    }
    void print(const std::vector<std::string>& names) const {
        if (n_all <= 0) { std::printf("Path stats: サンプルがありません\n"); return; }
        static const char* LOBE_NAME[LOBE_COUNT] = {"透過", "金属", "塗膜", "拡散", "(なし)"};
        static const char* SRC_NAME[SRC_COUNT] = {"直接光(影レイ)", "塗膜→ライトの山(NEE)", "鏡面→ライトの山", "鏡面→空", "拡散→空", "描き足し/イラストの空"};
        const double mean = sum_all / n_all, m2 = sq_all / n_all;
        std::printf("Path stats: %.0f サンプル、E[l] = %.4f、E[l²] = %.4f、標準偏差 = %.3f（平均の %.1f 倍）、ホタル抑制 %.3f%%\n",
                    n_all, mean, m2, std::sqrt(std::max(0.0, m2 - mean * mean)),
                    mean > 0 ? std::sqrt(std::max(0.0, m2 - mean * mean)) / mean : 0.0, 100.0 * clamped / n_all);
        std::printf("  最初の面 × 層            サンプル%%   明るさ%%   E[l²]%%   l>%.0f の割合\n", BRIGHT);
        for (int m = 0; m <= n_mats; ++m)
            for (int lb = 0; lb < LOBE_COUNT; ++lb) {
                const Acc& a = by_mat_lobe[(size_t)m * LOBE_COUNT + lb];
                if (a.n <= 0) continue;
                std::string nm = m < n_mats && m < (int)names.size() ? names[m] : (m < n_mats ? "(default)" : "(背景)");
                std::printf("  %-22s %-6s %7.2f   %7.2f   %7.2f   %8.3f%%\n", nm.c_str(), LOBE_NAME[lb],
                            100.0 * a.n / n_all, 100.0 * a.sum / std::max(1e-12, sum_all),
                            100.0 * a.sq / std::max(1e-12, sq_all), 100.0 * a.bright / a.n);
            }
        std::printf("  光の出どころ             明るさ%%   E[l²]%%   l>%.0f のうち主役%%\n", BRIGHT);
        double nb = 0;
        for (const auto& a : by_mat_lobe) nb += a.bright;
        for (int k = 0; k < SRC_COUNT; ++k)
            std::printf("  %-28s %7.2f   %7.2f   %7.2f\n", SRC_NAME[k], 100.0 * by_src[k].sum / std::max(1e-12, sum_all),
                        100.0 * by_src[k].sq / std::max(1e-12, sq_all), nb > 0 ? 100.0 * by_src[k].bright / nb : 0.0);
    }
};

// first_hit: カメラからの1本目の交差を呼び出し側ですでに求めてあるなら渡す（BVH を二重に走査しない）
//            nullptr なら1本目もここで調べる
// tally:     nullptr でなければ、明るさの内訳を記録する（--path-stats。乱数の使い方は変えないので画像は同じ）
Vec3 trace(Ray r, const BVH& bvh, const std::vector<Material>& mats, RNG& rng, int max_depth,
           const HitRecord* first_hit = nullptr, PathTally* tally = nullptr,
           bool allow_split = true, double init_coat_pdf = 0.0, double init_coat_alpha = 0.0) {
    Vec3 throughput(1.0);
    Vec3 radiance(0.0);
    bool specular_path = true;   // カメラから直接 or 鏡面反射で来た光線か
    int wl = -1;                 // 分散: この光線が運んでいる色（-1 = まだ全色、0/1/2 = R/G/B だけ）
    double coat_pdf = init_coat_pdf;   // COAT_NEE: 直前に塗膜で反射したなら、その方向を BSDF で引いた確率密度（0 = 違う）
    double coat_alpha = init_coat_alpha;   // そのときの塗膜の α（COAT_NEE_RATIO の切り替えを、当たったときと同じ判断にするため）

    for (int depth = 0; depth < max_depth; ++depth) {
        HitRecord rec;
        bool hit;
        if (depth == 0 && first_hit) { rec = *first_hit; hit = true; }
        else hit = bvh.hit(r, rec);
        if (!hit && COAT_NEE && coat_pdf > 0.0) {
            // 塗膜で反射して空に抜けた：なだらかな空はそのまま、ライトの山は MIS の重み w_B（β = 1 なら p_B/(p_B + p_L)）を掛けて足す
            //   （残りの w_L = 1 − w_B のぶんは、塗膜に当たったときの光源サンプリングで足してある）
            Vec3 d = r.d.normalize();
            Vec3 sky = throughput * sample_environment(d, false);
            Vec3 lights(0.0);
            for (const LobeLight& L : {key_light(), rim_light()}) {
                double pl = lobe_pdf(L, d);
                if (pl > 0.0) {
                    // 光源サンプリングをしなかったライトは、BSDF だけが受け持つので重み 1
                    double w = coat_nee_on(coat_alpha, L.e) ? mis_weight(coat_pdf, pl) : 1.0;
                    lights = lights + L.radiance * (std::pow(d.dot(L.axis), L.e) * w);
                }
            }
            radiance = radiance + sky + throughput * lights;
            if (tally) {
                tally->src[SRC_SPEC_SKY] = tally->src[SRC_SPEC_SKY] + sky;
                tally->src[SRC_SPEC_LIGHT] = tally->src[SRC_SPEC_LIGHT] + throughput * lights;
            }
            break;
        }
        coat_pdf = 0.0;
        if (!hit) {
            // 拡散反射のあとはライトを直接計算済みなので、空だけを足す（粒の原因だった二重カウントを防ぐ）
            radiance = radiance + throughput * sample_environment(r.d, specular_path);
            if (tally) {
                // 空の明るさを「ライトの山（キー/リム）」と「なだらかな空」に分けて記録する
                Vec3 sky = throughput * sample_environment(r.d, false);
                if (specular_path) {
                    tally->src[SRC_SPEC_SKY] = tally->src[SRC_SPEC_SKY] + sky;
                    tally->src[SRC_SPEC_LIGHT] = tally->src[SRC_SPEC_LIGHT] + throughput * sample_environment(r.d, true) - sky;
                } else {
                    tally->src[SRC_DIFF_SKY] = tally->src[SRC_DIFF_SKY] + sky;
                }
            }
            break;
        }

        const Material& mat = mats[rec.mat_id];
        if (tally && depth == 0) tally->mat = rec.mat_id;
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
            if (tally) tally->src[SRC_PAINT] = tally->src[SRC_PAINT] + throughput * Vec3(1.0) * (band * BAND_STRENGTH * mat.clearcoat);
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
                if (tally) tally->src[SRC_PAINT] = tally->src[SRC_PAINT] + throughput * tint * (hl * k);
            }
        }

        // 1. ガラス・宝石の屈折：GGX の粗い誘電体（Walter et al. 2007）
        //    金属と同じく「見えている微小面の法線 m」を VNDF で1つ引き、その m に対して
        //    正確な誘電体フレネル F(wo·m) の確率で反射、残りで屈折（スネル）する。
        //    重み = G2/G1(wo)（D と pdf は打ち消し合う）。roughness を上げるとすりガラスになる
        if (mat.transmission > 0.0 && rng.next() < mat.transmission) {
            if (tally && depth == 0) tally->lobe = LOBE_TRANS;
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
            if (tally && depth == 0) tally->lobe = LOBE_METAL;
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
            // COAT_SPLIT: カメラから最初に当たった面だけ、塗膜と下の色の両方を追う
            const bool split = COAT_SPLIT && !ILLUST && allow_split && depth == 0 && mat.clearcoat > 0.0;
            if (!ILLUST && mat.clearcoat > 0.0) {
                double alpha = std::max(1e-3, mat.roughness * mat.roughness);
                Vec3 t, b;
                onb(n, t, b);
                Vec3 wo_l((-unit_d).dot(t), (-unit_d).dot(b), (-unit_d).dot(n));
                if (wo_l.z <= 0.0) wo_l.z = 1e-4;
                wo_l = wo_l.normalize();
                if (COAT_NEE) {
                    // 光源サンプリング：キー/リムの山から方向を1本ずつ引き、塗膜の BRDF を掛けて影レイで足す
                    //   寄与 = throughput · f·cos · (L/pdf_L) · w_L、w_L = mis_weight(pdf_L, pdf_B)（β = 1 なら pdf_L / (pdf_L + pdf_B)）
                    for (const LobeLight& L : {key_light(), rim_light()}) {
                        double v1 = rng.next(), v2 = rng.next();
                        if (!coat_nee_on(alpha, L.e)) continue;   // 塗膜がライトの山よりずっと鋭い → BSDF に任せる（乱数の使い方は変えない）
                        Vec3 wi = sample_lobe(L, v1, v2);
                        if (wi.dot(gn) <= 0.0) continue;
                        CoatEval ce = coat_eval(wo_l, Vec3(wi.dot(t), wi.dot(b), wi.dot(n)), alpha, mat.clearcoat, split);
                        if (ce.fcos <= 0.0) continue;
                        double pl = lobe_pdf(L, wi);
                        if (pl <= 0.0 || !visible(bvh, p_off, wi)) continue;
                        Vec3 c = throughput * L.radiance * (2.0 * PI / (L.e + 1.0) * ce.fcos * mis_weight(pl, ce.pdf));
                        radiance = radiance + c;
                        if (tally) tally->src[SRC_COAT_NEE] = tally->src[SRC_COAT_NEE] + c;
                    }
                }
                double u1 = rng.next(), u2 = rng.next();
                Vec3 m_l = sample_ggx_vndf(wo_l, alpha, u1, u2);
                // P = 塗膜が光を返す割合、q = 塗膜を選ぶ確率（COAT_QMIN = 0 なら q = P で重み 1）
                double P = fresnel_dielectric(wo_l.dot(m_l), CLEARCOAT_IOR) * mat.clearcoat;
                if (split) {
                    // 塗膜の枝：反射した光線を別の道として最後まで追う（重み P·G2/G1、選ぶ確率 1 なので割り戻し不要）
                    Vec3 wi_l = reflect(-wo_l, m_l);
                    if (wi_l.z > 0.0) {
                        Vec3 next_dir = (t * wi_l.x + b * wi_l.y + n * wi_l.z).normalize();
                        if (next_dir.dot(gn) > 0) {
                            double lo = smith_lambda(wo_l, alpha), li = smith_lambda(wi_l, alpha);
                            Vec3 w = throughput * (P * (1.0 + lo) / (1.0 + lo + li));
                            double cpdf = COAT_NEE ? ggx_D(m_l.z, alpha) / (4.0 * wo_l.z * (1.0 + lo)) : 0.0;
                            PathTally sub;
                            Vec3 c = trace(Ray{rec.pos + gn * 1e-4, next_dir}, bvh, mats, rng, max_depth - depth - 1,
                                           nullptr, tally ? &sub : nullptr, false, cpdf, alpha);
                            radiance = radiance + w * c;
                            if (tally)
                                for (int k = 0; k < SRC_COUNT; ++k) tally->src[k] = tally->src[k] + w * sub.src[k];
                        }
                    }
                    // 下の色の枝：重み (1 − P) でこのまま続ける（下の !coat の所）
                    throughput = throughput * (1.0 - P);
                } else if (double q = coat_q(P); rng.next() < q) {
                    coat = true;
                    if (tally && depth == 0) tally->lobe = LOBE_COAT;
                    Vec3 wi_l = reflect(-wo_l, m_l);
                    if (wi_l.z <= 0.0) break;
                    Vec3 next_dir = (t * wi_l.x + b * wi_l.y + n * wi_l.z).normalize();
                    if (next_dir.dot(gn) <= 0) break;
                    double lo = smith_lambda(wo_l, alpha), li = smith_lambda(wi_l, alpha);
                    throughput = throughput * ((1.0 + lo) / (1.0 + lo + li));
                    if (COAT_QMIN > 0.0) throughput = throughput * (P / q);
                    // MIS 用に、この方向を BSDF で引いた確率密度を覚えておく（coat_eval の pdf と同じ式。h = m）
                    if (COAT_NEE) { coat_pdf = q * ggx_D(m_l.z, alpha) / (4.0 * wo_l.z * (1.0 + lo)); coat_alpha = alpha; }
                    r = {rec.pos + gn * 1e-4, next_dir};
                    specular_path = true;
                } else if (COAT_QMIN > 0.0) {
                    throughput = throughput * ((1.0 - P) / (1.0 - q));   // 下の色の層を選んだ分の割り戻し
                }
            }
            if (!coat) {
                if (tally && depth == 0) tally->lobe = LOBE_DIFFUSE;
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
                    if (tally) {
                        tally->src[SRC_NEE] = tally->src[SRC_NEE] + throughput * mat.color * direct;
                        tally->src[SRC_PAINT] = tally->src[SRC_PAINT] + throughput * mat.color * sky;
                    }
                    break;
                }
                radiance = radiance + throughput * mat.color * direct;
                if (tally) tally->src[SRC_NEE] = tally->src[SRC_NEE] + throughput * mat.color * direct;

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

// --heatmap: カメラからのレイで BVH をどれだけ調べたかを色にする
//   SAH や近い子優先の効果、「どこが重いか」（細い鎖が重なる所、蝶のふち など）が目で見える
//   参考: PBRT v4 7.3, Aila & Laine "Understanding the Efficiency of Ray Traversal on GPUs" (2009)
// 何を数えるか（--heatmap=名前 で選ぶ）
enum class HeatMetric {
    Nodes,    // 1本目のレイで箱の判定をしたノード数（既定。--heatmap / --heatmap=nodes）
    Tris,     // 1本目のレイで交差判定をした三角形の数（--heatmap=tris）
    Shadow,   // 1本目 + 当たった点からキー/リムへの影レイ2本のノード数の合計（--heatmap=shadow）
    Bloat,    // 1本目に当たった三角形の「箱のムダ」(AABB 表面積 ÷ 面積×2) の log2（--heatmap=bloat）
    Path,     // 1サンプルの経路全体（1本目 + 反射・屈折 + 影レイ + NEE）で調べたノード数の合計（--heatmap=path）
};

bool parse_heat_metric(const std::string& name, HeatMetric& m) {
    if (name == "nodes") m = HeatMetric::Nodes;
    else if (name == "tris") m = HeatMetric::Tris;
    else if (name == "shadow") m = HeatMetric::Shadow;
    else if (name == "bloat") m = HeatMetric::Bloat;
    else if (name == "path") m = HeatMetric::Path;
    else return false;
    return true;
}

int render_heatmap(const BVH& bvh, int W, int H, int SPP, bool ICON, HeatMetric metric, double fixed_scale,
                   const std::vector<Material>& mats, const std::vector<std::string>& mat_names, uint64_t seed,
                   const Vec3& cam_pos,
                   const Vec3& forward, const Vec3& right, const Vec3& up, double half_w, double half_h,
                   const std::string& out_path, double t_render) {
    int spp = std::max(1, SPP);
    // cost = 色にする値、nodes/tris/shadow = 表示用の内訳（1レイあたり）
    std::vector<double> cost((size_t)W * H, 0.0), node_cost((size_t)W * H, 0.0),
                        tri_cost((size_t)W * H, 0.0), shadow_cost((size_t)W * H, 0.0);
    const char* metric_name = metric == HeatMetric::Tris ? "tris" : metric == HeatMetric::Shadow ? "shadow"
                            : metric == HeatMetric::Bloat ? "bloat" : metric == HeatMetric::Path ? "path" : "nodes";
    // --heatmap=path の内訳（スレッドごと）: [0] 全体、[1 + m] = 最初に当たったマテリアル m。背景は [1 + mats.size()]
    struct PathCost { double samples = 0, nodes = 0, first = 0, rays = 0, any_rays = 0, any_nodes = 0, lb_rays = 0, lb_tris = 0, lb_occ = 0, any_occ = 0, any_occ_nodes = 0; };
    const size_t n_pc = mats.size() + 2;
    std::vector<std::vector<PathCost>> path_cost(metric == HeatMetric::Path ? omp_get_max_threads() : 0,
                                                 std::vector<PathCost>(n_pc));
    std::vector<double> bloat_sum((size_t)W * H, 0.0);
    std::vector<int> bloat_n((size_t)W * H, 0);
    std::cout << "Heatmap[" << metric_name << "] " << W << "x" << H << " (" << spp << " rays/pixel)..." << std::endl;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            if (metric == HeatMetric::Path) {
                // 本当の描画と同じ trace を呼び、その中で走査した全部のレイを g_trav_count に数える
                //   （ピクセル内の位置は乱数、ピンホール。色は捨てる。描画の乱数の使い方とは同じでなくてよい）
                std::vector<PathCost>& pc = path_cost[omp_get_thread_num()];
                RNG rng = RNG::for_pixel(x, y, seed);
                TraversalStats all;
                for (int s = 0; s < spp; ++s) {
                    double u = ((x + rng.next()) / W * 2.0 - 1.0) * half_w;
                    double v = ((1.0 - (y + rng.next()) / H) * 2.0 - 1.0) * half_h;
                    Ray cam_ray{cam_pos, (forward + right * u + up * v).normalize()};
                    TraversalStats one;
                    g_trav_count = &one;
                    HitRecord probe;
                    bool hit = bvh.hit(cam_ray, probe);
                    int first_nodes = one.nodes;
                    // 1本目は上の probe で数えたので trace に渡す（二重に数えない）。背景は空を足すだけで BVH を使わないので呼ばない
                    if (hit) trace(cam_ray, bvh, mats, rng, 10, &probe);
                    g_trav_count = nullptr;
                    size_t m = hit && probe.mat_id >= 0 && probe.mat_id < (int)mats.size() ? 1 + probe.mat_id : n_pc - 1;
                    for (size_t k : {(size_t)0, m}) {
                        pc[k].samples += 1; pc[k].nodes += one.nodes; pc[k].first += first_nodes;
                        pc[k].rays += one.rays; pc[k].any_rays += one.any_rays; pc[k].any_nodes += one.any_nodes;
                        pc[k].lb_rays += one.lb_rays; pc[k].lb_tris += one.lb_tris; pc[k].lb_occ += one.lb_occ; pc[k].any_occ += one.any_occ; pc[k].any_occ_nodes += one.any_occ_nodes;
                    }
                    all.nodes += one.nodes; all.tris += one.tris; all.any_nodes += one.any_nodes;
                    node_cost[(size_t)y * W + x] += first_nodes;
                }
                size_t i = (size_t)y * W + x;
                node_cost[i] /= spp;
                tri_cost[i] = (double)all.tris / spp;
                shadow_cost[i] = (double)all.any_nodes / spp;
                cost[i] = (double)all.nodes / spp;
                continue;
            }
            RNG rng = RNG::for_pixel(x, y);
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
    } else if (metric == HeatMetric::Path) {
        std::vector<PathCost> t(n_pc);
        for (const auto& pc : path_cost)
            for (size_t k = 0; k < n_pc; ++k) {
                t[k].samples += pc[k].samples; t[k].nodes += pc[k].nodes; t[k].first += pc[k].first;
                t[k].rays += pc[k].rays; t[k].any_rays += pc[k].any_rays; t[k].any_nodes += pc[k].any_nodes;
                t[k].lb_rays += pc[k].lb_rays; t[k].lb_tris += pc[k].lb_tris; t[k].lb_occ += pc[k].lb_occ; t[k].any_occ += pc[k].any_occ; t[k].any_occ_nodes += pc[k].any_occ_nodes;
            }
        const PathCost& a = t[0];
        double ns = std::max(1.0, a.samples);
        std::printf("Heatmap[path]: 1サンプルあたり ノード 平均 %.1f（1本目 %.1f / 2本目以降の反射・屈折 %.1f / 影レイ %.1f）、"
                    "レイ %.2f 本（うち影レイ %.2f 本）/ ピクセルの最大 %.1f（黄色 = %.0f ノード以上）\n",
                    a.nodes / ns, a.first / ns, (a.nodes - a.first - a.any_nodes) / ns, a.any_nodes / ns,
                    a.rays / ns, a.any_rays / ns, mx, scale);
        // 背景のサンプル（1本目だけで終わる）を除いた「モデルに当たったサンプル」だけの平均も出す（アイコンは背景が 8 割）
        const PathCost& bg = t[n_pc - 1];
        double nm_s = a.samples - bg.samples;
        if (nm_s > 0)
            std::printf("  モデルの上だけ: ノード %.1f（1本目 %.1f / 2本目以降 %.1f / 影レイ %.1f）、レイ %.2f 本（うち影レイ %.2f 本）\n",
                        (a.nodes - bg.nodes) / nm_s, (a.first - bg.first) / nm_s,
                        (a.nodes - a.first - a.any_nodes - (bg.nodes - bg.first - bg.any_nodes)) / nm_s,
                        (a.any_nodes - bg.any_nodes) / nm_s, (a.rays - bg.rays) / nm_s, (a.any_rays - bg.any_rays) / nm_s);
        if (a.any_rays > 0) {
            // 影レイのうち実際に影だった割合（ライトバッファで答えた分も含む）と、BVH で走査した影レイの内訳
            double bvh_rays = a.any_rays - a.lb_rays, lit = bvh_rays - a.any_occ;
            std::printf("  影レイのうち影だった割合 %.2f%%（残りは何にも当たらず光が届いた）\n",
                        100.0 * (a.any_occ + a.lb_occ) / a.any_rays);
            if (bvh_rays > 0)
                std::printf("  BVH で走査した影レイ %.0f 本: 影だった 1本あたり %.1f ノード / 光が届いた 1本あたり %.1f ノード（影レイのノードの %.1f%%）\n",
                            bvh_rays, a.any_occ > 0 ? a.any_occ_nodes / a.any_occ : 0.0, lit > 0 ? (a.any_nodes - a.any_occ_nodes) / lit : 0.0,
                            100.0 * (a.any_nodes - a.any_occ_nodes) / std::max(1.0, a.any_nodes));
        }
        if (a.lb_rays > 0)
            std::printf("  ライトバッファ: 影レイの %.1f%% を BVH を使わずに判定（1本あたり三角形 %.2f 個）\n",
                        100.0 * a.lb_rays / std::max(1.0, a.any_rays), a.lb_tris / a.lb_rays);
        std::printf("  最初に当たった物        サンプル%%   ノード/サンプル   レイ/サンプル   ノードの割合%%\n");
        for (size_t k = 1; k < n_pc; ++k) {
            const PathCost& c = t[k];
            if (c.samples <= 0) continue;
            std::string nm = k == n_pc - 1 ? "(背景)" : k - 1 < mat_names.size() ? mat_names[k - 1] : "(default)";
            std::printf("  %-22s %8.2f   %14.1f   %12.2f   %10.2f\n", nm.c_str(), 100.0 * c.samples / ns,
                        c.nodes / c.samples, c.rays / c.samples, 100.0 * c.nodes / std::max(1.0, a.nodes));
        }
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
    //       ./render 4 512 512 icon --heatmap=tris   … 三角形の判定数で色付け（=shadow で影レイ込みのノード数）
    //       ./render 8 256 256 icon --bvh-stats      … BVH の質（SAH コスト・葉の大きさ・三角形の箱のムダ）を表示
    //       ./render 16 256 256 icon --path-stats    … 明るさとノイズの内訳（どの層・どの光から来たか）を表示（写実モードの白い粒の調査）
    //       ./render 4 256 256 icon --heatmap=bloat  … 当たった三角形の「箱のムダ」を色にする
    //       ./render 8 256 256 icon --heatmap=path   … 経路全体（反射・屈折・影レイ・NEE まで）のノード数（写実モードの重い所）
    //       ./render 4 256 256 icon --heatmap --heatmap-scale=130  … 黄色の値を固定（変更前後を同じ目盛りで比べる）
    //       ./render 64 512 512 icon --camera cameras/example.txt … カメラ（構図）を key=value のファイルで上書き
    //       （カメラ設定に aperture = 0.02 / focus = 0 を書くと被写界深度。cameras/dof.txt）
    //       ./render 4096 256 256 icon --seed 2 -o ref.png … 乱数の種を変える（収束の計測で「別の乱数で作った正解」に）
    //       ./render 64 512 512 icon --presplit      … 細長い三角形を箱ごと分けてから BVH を作る（=8 と同じ。--presplit=4 など）
    // -o などのオプションを先に取り除き、残りを従来どおり位置で解釈する（既存の引数の意味は変えない）
    std::string out_path;   // 空なら従来どおり日時から名前を作る
    bool HEATMAP = false;   // --heatmap: 色の代わりに「1本目のレイで BVH を何ノード調べたか」を描く（デバッグ用）
    HeatMetric heat_metric = HeatMetric::Nodes;   // --heatmap=tris / --heatmap=shadow で数えるものを変える
    std::string camera_path;   // --camera ファイル名: カメラ設定（key=value）で構図を上書き
    double heat_scale = 0.0;   // --heatmap-scale=N: 黄色にする値を固定（0 = 上位 1% に自動で合わせる）
    bool PATH_STATS = false; // --path-stats: 1 サンプルの明るさの内訳（どの層・どの光から来たか）を表示（画像は同じ）
    bool BVH_STATS = false; // --bvh-stats: BVH を作ったあとに統計を表示（描画はいつもどおり行う）
    uint64_t SEED = 1337;   // --seed N: ピクセルごとの乱数の種に混ぜる値（既定 1337 = 従来どおりの画像。正解画像を「別の乱数」で作るときに）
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
        } else if (a == "--seed") {
            if (i + 1 >= argc) {
                std::cerr << "--seed のあとに整数を書いてください（例: --seed 2）" << std::endl;
                return 1;
            }
            SEED = std::strtoull(argv[++i], nullptr, 10);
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
        } else if (a == "--path-stats") {
            PATH_STATS = true;
        } else if (a.rfind("--heatmap=", 0) == 0) {
            HEATMAP = true;
            if (!parse_heat_metric(a.substr(10), heat_metric)) {
                std::cerr << "--heatmap= のあとは nodes / tris / shadow / bloat / path のどれかにしてください: " << a << std::endl;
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
    bvh.build(std::move(tris), PRESPLIT);
    if (PRESPLIT > 0.0)
        std::cout << "Presplit (箱のムダ > " << PRESPLIT << "): " << bvh.num_input_tris << " triangles → "
                  << bvh.tris.size() << " refs" << std::endl;
    std::cout << "BVH: " << bvh.nodes.size() << " nodes, depth " << bvh.max_depth << ", built in "
              << (int)((omp_get_wtime() - t_build) * 1000) << " ms" << std::endl;
    if (LIGHT_BUFFER) {
        double t_lb = omp_get_wtime();
        g_lb_key.build(bvh, KEY_DIR, LIGHT_BUFFER_RES);
        g_lb_rim.build(bvh, RIM_DIR, LIGHT_BUFFER_RES);
        std::cout << "LightBuffer: key " << g_lb_key.gu << "x" << g_lb_key.gv << " cells / " << g_lb_key.idx.size()
                  << " entries, rim " << g_lb_rim.gu << "x" << g_lb_rim.gv << " / " << g_lb_rim.idx.size()
                  << " entries, built in " << (int)((omp_get_wtime() - t_lb) * 1000) << " ms" << std::endl;
    }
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

    std::vector<std::string> heat_names;
    for (const auto& m : obj_mats) heat_names.push_back(m.name);
    if (HEATMAP) return render_heatmap(bvh, W, H, SPP, ICON, heat_metric, heat_scale, mats, heat_names, SEED, cam_pos, forward, right, up, half_w, half_h,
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
    std::vector<PathStats> path_stats;   // --path-stats: スレッドごとの集計
    if (PATH_STATS) path_stats.assign(omp_get_max_threads(), PathStats((int)mats.size()));
    #pragma omp parallel for schedule(dynamic, 1)
    for (int ti = 0; ti < n_tiles; ++ti) {
        PathStats* pstat = PATH_STATS ? &path_stats[omp_get_thread_num()] : nullptr;
        const int x0 = (ti % tiles_x) * TILE, y0 = (ti / tiles_x) * TILE;
        const int x1 = std::min(W, x0 + TILE), y1 = std::min(H, y0 + TILE);
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                RNG rng = RNG::for_pixel(x, y, SEED);   // ピクセルごとに独立した乱数（--seed で種を変えられる）
                const PixelSampler psamp(x, y);   // SAMPLER = 1/2 のときのピクセル内の位置（低差異列）
                Vec3 col(0);
                double lum_sq = 0;   // デノイズ用: 明るさの2乗の和（分散の推定）
                int hits = 0;   // カメラから直接モデルに当たったサンプル数（背景との境界のアンチエイリアス用）
                for (int s = 0; s < SPP; ++s) {
                    // サンプル位置はピクセルフィルタの形どおりにばらまく（Box なら従来どおりピクセル内で一様）
                    double j1, j2;
                    if constexpr (SAMPLER == 0) { j1 = rng.next(); j2 = rng.next(); }   // 従来どおり（出力も完全一致）
                    else psamp.get(s, j1, j2);
                    double u = ((x + pixel_jitter(j1)) / W * 2.0 - 1.0) * half_w;
                    double v = ((1.0 - (y + pixel_jitter(j2)) / H) * 2.0 - 1.0) * half_h;
                    Vec3 dir = (forward + right * u + up * v).normalize();
                    Ray cam_ray{cam_pos, dir};
                    if (lens_r > 0.0) {
                        // 薄レンズ：ピントの平面上の点（ピンホールのレイが通る点）に、レンズ上のランダムな点から向かう
                        //   ピント面にある物はどのレンズ位置からでも同じ点に写る → くっきり、それ以外はぼける
                        //   （aperture = 0 のときは乱数を余分に使わないので、今までと同じ画像になる）
                        Vec3 focal_pt = cam_pos + (forward + right * u + up * v) * focus_dist;
                        //   SAMPLER = 2 ならレンズ上の位置も Sobol + Owen（ボケの中のざらつきが減る）。0/1 は従来どおり乱数
                        double lx, ly;
                        if constexpr (SAMPLER == 2) {
                            double l1, l2;
                            psamp.lens(s, l1, l2);
                            concentric_disk(l1, l2, lx, ly);
                        } else {
                            concentric_disk(rng.next(), rng.next(), lx, ly);   // 従来どおり（出力も完全一致）
                        }
                        Vec3 o = cam_pos + (right * lx + up * ly) * lens_r;
                        cam_ray = {o, (focal_pt - o).normalize()};
                    }
                    Vec3 c;
                    PathTally tally;
                    PathTally* tp = pstat ? &tally : nullptr;
                    if (ICON) {
                        // 1本目の交差をここで1回だけ求め、当たったらそのまま trace に渡す
                        // （以前は「当たったか」を調べたあと trace の中でもう一度同じレイを走査していた）
                        HitRecord probe;
                        if (!bvh.hit(cam_ray, probe)) continue;  // 背景は後で単色で塗る
                        ++hits;
                        c = trace(cam_ray, bvh, mats, rng, 10, &probe, tp);
                    } else {
                        c = trace(cam_ray, bvh, mats, rng, 10, nullptr, tp);
                    }
                    // ホタル（極端に明るい点）を抑える
                    double m = std::max({c.x, c.y, c.z});
                    if (m > 20.0) c = c * (20.0 / m);
                    if (pstat) pstat->add(tally, m > 20.0 ? 20.0 / m : 1.0);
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
    if (PATH_STATS) {
        PathStats total((int)mats.size());
        for (const auto& ps : path_stats) total.merge(ps);
        std::vector<std::string> names;
        for (const auto& m : obj_mats) names.push_back(m.name);
        total.print(names);
    }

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