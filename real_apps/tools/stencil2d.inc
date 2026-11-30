// ===== BEGIN STENCIL2D FRAMEWORK =====
// 2-D iterative stencil with temporal blocking, shared by the stencil apps
// (edit tools/stencil2d.inc, then run tools/sync_harness.py).
// The app defines before this block: CellT (cell type), NF (fields per cell),
// NA (read-only aux fields), BCMODE (BC_CONST / BC_CLAMP / BC_PERIODIC) and
// struct Op { CellT bc(int f) const; template <class A> void update(const A& a, int t, CellT* out) const; }.
// update() computes the NF new values of one cell from a(f, dy, dx) (field f of
// the neighbour at dy, dx, |dy|,|dx| <= radius) and a.aux(k); t is the global
// time step.
//
// Baseline (no clusters): every block owns a tile of tx x ty cells and loads it
// with a ghost zone of G = radius*S cells on every side (S = time steps per
// launch).  It then runs S steps in shared memory on a shrinking region, the
// trapezoid of Rodinia hotspot/pathfinder.  The ghost cells are recomputed
// redundantly by the neighbouring blocks.
// DSM: the cluster (CX x CY blocks) acts like one large tile.  Only the
// cluster's outer edge has a ghost zone of G cells; it is owned by the edge
// blocks.  After every step each block copies the radius-wide ring around its
// own region from its neighbours' shared memory (cluster.map_shared_rank), so
// the blocks inside a cluster never load or recompute each other's cells.
// Optional hooks of Op: `__device__ void prologue()` runs once per thread at
// the start of each launch (on a private copy of Op), and the host-side
// StencilProblem hooks below let an app add launches (e.g. a reduction)
// before every stencil launch.
#include <functional>
#include <type_traits>
enum { BC_CONST = 0, BC_CLAMP = 1, BC_PERIODIC = 2 };
#define NA_ARR (NA > 0 ? NA : 1)
template <class T, class = void>
struct st_has_prologue : std::false_type {};
template <class T>
struct st_has_prologue<T, decltype(std::declval<T&>().prologue(), void())> : std::true_type {};
template <class T>
__device__ __forceinline__ void st_prologue(T& o) {
    if constexpr (st_has_prologue<T>::value) o.prologue();
}

struct KP {
    const CellT* in[NF];
    CellT* out[NF];
    const CellT* aux[NA_ARR];
    int nx, ny, tx, ty;  // domain and tile size (cells)
    int R, S, t0;        // radius, steps in this launch, first global step
    Op op;
};

__host__ __device__ __forceinline__ int st_wrap(int v, int n) {
    v %= n;
    return v < 0 ? v + n : v;
}
__host__ __device__ __forceinline__ int st_clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// Neighbour access for one cell held in shared memory.
struct DevNb {
    const CellT* buf;   // field 0 of the current buffer set
    const CellT* auxb;  // aux field 0
    int fsz, idx, stride, gy, gx, nx, ny;
    bool edge;          // within radius of the domain edge: reads are redirected
    const Op& op;
    __device__ __forceinline__ CellT operator()(int f, int dy, int dx) const {
        if (BCMODE != BC_PERIODIC && edge) {
            int y = gy + dy, x = gx + dx;
            if (BCMODE == BC_CONST) {
                if (y < 0 || y >= ny || x < 0 || x >= nx) return op.bc(f);
            } else {
                y = st_clampi(y, 0, ny - 1);
                x = st_clampi(x, 0, nx - 1);
            }
            return buf[f * fsz + idx + (y - gy) * stride + (x - gx)];
        }
        return buf[f * fsz + idx + dy * stride + dx];
    }
    __device__ __forceinline__ CellT aux(int k) const { return auxb[k * fsz + idx]; }
};

__device__ __forceinline__ void st_load_cell(const KP& p, CellT* buf, CellT* aux, int fsz, int li, int gy, int gx) {
    if (BCMODE == BC_PERIODIC) {
        gy = st_wrap(gy, p.ny);
        gx = st_wrap(gx, p.nx);
    } else if (gy < 0 || gy >= p.ny || gx < 0 || gx >= p.nx) {
        return;  // outside the domain: never read (reads are redirected)
    }
    const size_t g = (size_t)gy * p.nx + gx;
#pragma unroll
    for (int f = 0; f < NF; ++f) buf[f * fsz + li] = p.in[f][g];
#pragma unroll
    for (int k = 0; k < NA; ++k) aux[k * fsz + li] = p.aux[k][g];
}

// ---------------------------------------------------------------------------
// Baseline body: per-block trapezoid with a ghost zone of G = R*S cells.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void stencil_base(const KP& p) {
    Op op = p.op;
    st_prologue(op);
    const int G = p.R * p.S;
    const int W = p.tx + 2 * G, H = p.ty + 2 * G, fsz = W * H;
    CellT* bufA = reinterpret_cast<CellT*>(SMEM);
    CellT* bufB = bufA + NF * fsz;
    CellT* aux = bufB + NF * fsz;
    const int x0 = blockIdx.x * p.tx - G, y0 = blockIdx.y * p.ty - G;  // global coords of local (0,0)
    for (int ly = threadIdx.y; ly < H; ly += blockDim.y)
        for (int lx = threadIdx.x; lx < W; lx += blockDim.x) st_load_cell(p, bufA, aux, fsz, ly * W + lx, y0 + ly, x0 + lx);
    __syncthreads();
    CellT* cur = bufA;
    CellT* nxt = bufB;
    for (int s = 0; s < p.S; ++s) {
        const int lo = p.R * (s + 1);
        for (int ly = lo + threadIdx.y; ly < H - lo; ly += blockDim.y) {
            const int gy = y0 + ly;
            for (int lx = lo + threadIdx.x; lx < W - lo; lx += blockDim.x) {
                const int gx = x0 + lx;
                if (BCMODE != BC_PERIODIC && (gy < 0 || gy >= p.ny || gx < 0 || gx >= p.nx)) continue;
                const int li = ly * W + lx;
                const bool edge = BCMODE != BC_PERIODIC && (gy < p.R || gy >= p.ny - p.R || gx < p.R || gx >= p.nx - p.R);
                DevNb a{cur, aux, fsz, li, W, gy, gx, p.nx, p.ny, edge, op};
                CellT o[NF];
                op.update(a, p.t0 + s, o);
#pragma unroll
                for (int f = 0; f < NF; ++f) nxt[f * fsz + li] = o[f];
            }
        }
        __syncthreads();
        CellT* t = cur;
        cur = nxt;
        nxt = t;
    }
    for (int ly = G + threadIdx.y; ly < G + p.ty; ly += blockDim.y) {
        const int gy = y0 + ly;
        if (gy >= p.ny) continue;
        for (int lx = G + threadIdx.x; lx < G + p.tx; lx += blockDim.x) {
            const int gx = x0 + lx;
            if (gx >= p.nx) continue;
            const size_t g = (size_t)gy * p.nx + gx;
#pragma unroll
            for (int f = 0; f < NF; ++f) p.out[f][g] = cur[f * fsz + ly * W + lx];
        }
    }
}

// ---------------------------------------------------------------------------
// DSM body: cluster-level trapezoid, ring exchange through DSM every step.
// ---------------------------------------------------------------------------
struct StGeo {  // geometry of one block inside its cluster
    int CX, CY, R, G, WB, HB, fsz;
    int cx0, cy0, cw, ch;   // cluster tile origin and size (global cells)
    int ox0, oy0, OW, OH;   // own region origin and size
};
__device__ __forceinline__ StGeo st_geo(const KP& p, const dim3& cd, const dim3& ci) {
    StGeo g;
    g.CX = cd.x; g.CY = cd.y; g.R = p.R; g.G = p.R * p.S;
    g.WB = p.tx + (g.CX == 1 ? 2 * g.G : g.G) + 2 * g.R;
    g.HB = p.ty + (g.CY == 1 ? 2 * g.G : g.G) + 2 * g.R;
    g.fsz = g.WB * g.HB;
    g.cx0 = (blockIdx.x - ci.x) * p.tx;
    g.cy0 = (blockIdx.y - ci.y) * p.ty;
    g.cw = g.CX * p.tx;
    g.ch = g.CY * p.ty;
    const int bx0 = blockIdx.x * p.tx, by0 = blockIdx.y * p.ty;
    g.ox0 = bx0 - (ci.x == 0 ? g.G : 0);
    g.oy0 = by0 - (ci.y == 0 ? g.G : 0);
    g.OW = p.tx + (ci.x == 0 ? g.G : 0) + ((int)ci.x == g.CX - 1 ? g.G : 0);
    g.OH = p.ty + (ci.y == 0 ? g.G : 0) + ((int)ci.y == g.CY - 1 ? g.G : 0);
    return g;
}
// Copies the R-wide ring around the own region of `local` from the owners'
// buffers at the same offset (remote shared memory).
__device__ __forceinline__ void st_fill_ring(const KP& p, const StGeo& g, CellT* local, cg::cluster_group& cl) {
    const int R = g.R, RW = g.OW + 2 * R;
    const int nTop = R * RW, nSide = g.OH * R, total = 2 * nTop + 2 * nSide;
    const int nthr = blockDim.x * blockDim.y, tid = threadIdx.y * blockDim.x + threadIdx.x;
    for (int i = tid; i < total; i += nthr) {
        int ly, lx;
        if (i < nTop) { ly = i / RW; lx = i % RW; }
        else if (i < 2 * nTop) { const int j = i - nTop; ly = R + g.OH + j / RW; lx = j % RW; }
        else {
            const int j = i - 2 * nTop, side = j / nSide, k = j % nSide;
            ly = R + k / R;
            lx = side == 0 ? k % R : R + g.OW + k % R;
        }
        const int gy = g.oy0 - R + ly, gx = g.ox0 - R + lx;
        if (gx < g.cx0 - g.G || gx >= g.cx0 + g.cw + g.G || gy < g.cy0 - g.G || gy >= g.cy0 + g.ch + g.G) continue;
        if (BCMODE != BC_PERIODIC && (gy < 0 || gy >= p.ny || gx < 0 || gx >= p.nx)) continue;
        const int dx = gx - g.cx0, dy = gy - g.cy0;
        const int ix = dx < 0 ? 0 : min(dx / p.tx, g.CX - 1);
        const int iy = dy < 0 ? 0 : min(dy / p.ty, g.CY - 1);
        const int oox0 = g.cx0 + ix * p.tx - (ix == 0 ? g.G : 0);
        const int ooy0 = g.cy0 + iy * p.ty - (iy == 0 ? g.G : 0);
        const int ridx = (gy - ooy0 + R) * g.WB + (gx - oox0 + R);
        const CellT* rb = cl.map_shared_rank(local, ix + iy * g.CX);
        const int li = ly * g.WB + lx;
#pragma unroll
        for (int f = 0; f < NF; ++f) local[f * g.fsz + li] = rb[f * g.fsz + ridx];
    }
}

__device__ __forceinline__ void stencil_dsm(const KP& p) {
    Op op = p.op;
    st_prologue(op);
    cg::cluster_group cl = cg::this_cluster();
    const StGeo g = st_geo(p, cl.dim_blocks(), cl.block_index());
    const int R = g.R, fsz = g.fsz;
    CellT* bufA = reinterpret_cast<CellT*>(SMEM);
    CellT* bufB = bufA + NF * fsz;
    CellT* aux = bufB + NF * fsz;
    // own region (tile + the cluster ghost zone on outer sides) from global memory
    for (int ly = threadIdx.y; ly < g.OH; ly += blockDim.y)
        for (int lx = threadIdx.x; lx < g.OW; lx += blockDim.x)
            st_load_cell(p, bufA, aux, fsz, (ly + R) * g.WB + lx + R, g.oy0 + ly, g.ox0 + lx);
    cl.sync();
    st_fill_ring(p, g, bufA, cl);
    __syncthreads();
    CellT* cur = bufA;
    CellT* nxt = bufB;
    for (int s = 0; s < p.S; ++s) {
        const int e = g.G - R * (s + 1);  // cells still valid after this step: within e of the cluster tile
        const int xa = max(g.ox0, g.cx0 - e), xb = min(g.ox0 + g.OW, g.cx0 + g.cw + e);
        const int ya = max(g.oy0, g.cy0 - e), yb = min(g.oy0 + g.OH, g.cy0 + g.ch + e);
        for (int gy = ya + threadIdx.y; gy < yb; gy += blockDim.y) {
            for (int gx = xa + threadIdx.x; gx < xb; gx += blockDim.x) {
                if (BCMODE != BC_PERIODIC && (gy < 0 || gy >= p.ny || gx < 0 || gx >= p.nx)) continue;
                const int li = (gy - g.oy0 + R) * g.WB + (gx - g.ox0 + R);
                const bool edge = BCMODE != BC_PERIODIC && (gy < p.R || gy >= p.ny - p.R || gx < p.R || gx >= p.nx - p.R);
                DevNb a{cur, aux, fsz, li, g.WB, gy, gx, p.nx, p.ny, edge, op};
                CellT o[NF];
                op.update(a, p.t0 + s, o);
#pragma unroll
                for (int f = 0; f < NF; ++f) nxt[f * fsz + li] = o[f];
            }
        }
        cl.sync();  // every block finished step s (and its reads of the ring)
        if (s + 1 < p.S) {
            st_fill_ring(p, g, nxt, cl);
            __syncthreads();
        }
        CellT* t = cur;
        cur = nxt;
        nxt = t;
    }
    // No remote access after the last cl.sync(), so blocks may exit freely.
    const int bx0 = blockIdx.x * p.tx, by0 = blockIdx.y * p.ty;
    for (int y = threadIdx.y; y < p.ty; y += blockDim.y) {
        const int gy = by0 + y;
        if (gy >= p.ny) continue;
        for (int x = threadIdx.x; x < p.tx; x += blockDim.x) {
            const int gx = bx0 + x;
            if (gx >= p.nx) continue;
            const int li = (gy - g.oy0 + R) * g.WB + (gx - g.ox0 + R);
            const size_t gi = (size_t)gy * p.nx + gx;
#pragma unroll
            for (int f = 0; f < NF; ++f) p.out[f][gi] = cur[f * fsz + li];
        }
    }
}

// ---------------------------------------------------------------------------
// Host side: CPU reference and the driver that runs and checks both versions.
// ---------------------------------------------------------------------------
struct HostNb {
    const CellT* const* f;    // NF fields (full grid)
    const CellT* const* auxf; // NA aux fields
    int y, x, nx, ny;
    const Op& op;
    __host__ __device__ CellT operator()(int fi, int dy, int dx) const {
        int yy = y + dy, xx = x + dx;
        if (BCMODE == BC_PERIODIC) {
            yy = st_wrap(yy, ny);
            xx = st_wrap(xx, nx);
        } else if (BCMODE == BC_CLAMP) {
            yy = st_clampi(yy, 0, ny - 1);
            xx = st_clampi(xx, 0, nx - 1);
        } else if (yy < 0 || yy >= ny || xx < 0 || xx >= nx) {
            return op.bc(fi);
        }
        return f[fi][(size_t)yy * nx + xx];
    }
    __host__ __device__ CellT aux(int k) const { return auxf[k][(size_t)y * nx + x]; }
};

struct StencilProblem {
    std::vector<std::vector<CellT>> f;    // NF initial fields, nx*ny each
    std::vector<std::vector<CellT>> aux;  // NA read-only fields
    int R = 1;                            // stencil radius
    double rtol = 1e-4, atol = 1e-5;      // CPU reference tolerance (0, 0 = exact)
    double pair_rtol = 1e-5, pair_atol = 1e-6;
    int sub = 1;  // stencil steps per app iteration (iters and steps count app iterations)
    // before every stencil launch (it = app iteration of its first step): may
    // change p and launch more kernels; returns the number of extra launches
    std::function<int(KP& p, const Launch& L, void (*k)(const KP), long long it)> before_launch;
    std::function<void()> on_reset;  // extra (untimed) reset before each run
    // CPU reference: called at the start of every app iteration
    std::function<void(long long it, const std::vector<std::vector<CellT>>& f, Op& op)> cpu_iteration;
};

static void stencil_cpu(const Cfg& c, const Op& op0, const StencilProblem& pr, std::vector<std::vector<CellT>>& out) {
    const int nx = (int)c.nx, ny = (int)c.ny;
    Op op = op0;
    std::vector<std::vector<CellT>> a = pr.f, b = pr.f;
    const CellT* auxp[NA_ARR] = {nullptr};
    for (int k = 0; k < NA; ++k) auxp[k] = pr.aux[k].data();
    for (long long t = 0; t < c.iters * pr.sub; ++t) {
        if (pr.cpu_iteration && t % pr.sub == 0) pr.cpu_iteration(t / pr.sub, a, op);
        const CellT* fp[NF];
        for (int f = 0; f < NF; ++f) fp[f] = a[f].data();
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x) {
                HostNb nb{fp, auxp, y, x, nx, ny, op};
                CellT o[NF];
                op.update(nb, (int)t, o);
                for (int f = 0; f < NF; ++f) b[f][(size_t)y * nx + x] = o[f];
            }
        std::swap(a, b);
    }
    out = a;
}

static int stencil_main(const Cfg& c, const Dev& d, const Op& op, const StencilProblem& pr,
                        void (*kbase)(const KP), void (*kdsm)(const KP)) {
    if (c.nx < 1 || c.ny < 1 || c.nx * c.ny > (1LL << 31)) return bad_config("nx, ny >= 1 and nx*ny <= 2^31");
    if (c.iters < 1 || c.steps < 1) return bad_config("iters and steps must be >= 1");
    if (c.tile_x < pr.R || c.tile_y < pr.R) return bad_config("tile_x and tile_y must be >= the radius (%d)", pr.R);
    if (c.bx < 1 || c.by < 1 || c.bx * c.by > 1024 || (c.bx * c.by) % 32) return bad_config("bx*by must be a multiple of 32 and <= 1024");
    if (!valid_cluster(c.cluster)) return bad_config("cluster must be 1, 2, 4, 8 or 16");
    if (c.cshape < 0 || c.cshape > 2) return bad_config("cshape must be 0, 1 or 2");
    const int nx = (int)c.nx, ny = (int)c.ny, tx = (int)c.tile_x, ty = (int)c.tile_y, R = pr.R;
    const long long total_steps = c.iters * pr.sub;
    const int S = (int)std::min(c.steps, c.iters) * pr.sub, G = R * S;
    const size_t N = (size_t)nx * ny;
    const dim3 cd = cluster_dims(c.cluster, c.cshape);
    const dim3 blk((unsigned)c.bx, (unsigned)c.by);
    Launch Lb, Ld;
    Lb.grid = dim3((unsigned)cdiv(nx, tx), (unsigned)cdiv(ny, ty));
    Lb.block = blk;
    Lb.smem = (size_t)(2 * NF + NA) * (tx + 2 * G) * (ty + 2 * G) * sizeof(CellT);
    Ld.grid = dim3(round_up(Lb.grid.x, cd.x), round_up(Lb.grid.y, cd.y));
    Ld.block = blk;
    Ld.cluster = cd;
    Ld.use_cluster = true;
    const int WB = tx + (cd.x == 1 ? 2 * G : G) + 2 * R, HB = ty + (cd.y == 1 ? 2 * G : G) + 2 * R;
    Ld.smem = (size_t)(2 * NF + NA) * WB * HB * sizeof(CellT);
    printf("stencil: radius %d, %d steps per launch (ghost zone %d), %lld launches; cluster %ux%u covers %ux%u cells\n",
           R, S, G, cdiv(total_steps, S), cd.x, cd.y, cd.x * tx, cd.y * ty);
    const double bytes = (double)(2 * NF + NA) * N * sizeof(CellT);
    if (!fits_device(bytes)) return no_fit("fields", bytes);

    // CPU reference
    std::vector<std::vector<CellT>> ref;
    const double cost = (double)N * total_steps * NF;
    const bool do_ref = c.check == 2 || (c.check == 1 && cost <= 2.5e9);
    if (do_ref) stencil_cpu(c, op, pr, ref);

    DBuf<CellT> A(NF * N), B(NF * N), X(std::max<size_t>(NA * N, 1));
    for (int k = 0; k < NA; ++k) CK(cudaMemcpy(X.p + k * N, pr.aux[k].data(), N * sizeof(CellT), cudaMemcpyHostToDevice));
    std::vector<CellT> init(NF * N);
    for (int f = 0; f < NF; ++f) std::copy(pr.f[f].begin(), pr.f[f].end(), init.begin() + f * N);
    CellT* result = nullptr;
    auto reset = [&] {
        A.up(init);
        if (pr.on_reset) pr.on_reset();
    };
    auto make_run = [&](void (*k)(const KP), const Launch& L) {
        return [&, k, L] {
            CellT* cur = A.p;
            CellT* oth = B.p;
            int nl = 0;
            for (long long t0 = 0; t0 < total_steps; t0 += S) {
                KP p;
                for (int f = 0; f < NF; ++f) {
                    p.in[f] = cur + f * N;
                    p.out[f] = oth + f * N;
                }
                for (int a = 0; a < NA_ARR; ++a) p.aux[a] = X.p + (NA > 0 ? a * N : 0);
                p.nx = nx; p.ny = ny; p.tx = tx; p.ty = ty;
                p.R = R; p.S = (int)std::min<long long>(S, total_steps - t0); p.t0 = (int)t0;
                p.op = op;
                if (pr.before_launch) nl += pr.before_launch(p, L, k, t0 / pr.sub);
                launch(L, k, p);
                std::swap(cur, oth);
                ++nl;
            }
            result = cur;
            return nl;
        };
    };
    auto fetch = [&] {
        std::vector<CellT> h(NF * N);
        CK(cudaMemcpy(h.data(), result, NF * N * sizeof(CellT), cudaMemcpyDeviceToHost));
        return h;
    };
    std::vector<CellT> refflat;
    if (do_ref) {
        refflat.resize(NF * N);
        for (int f = 0; f < NF; ++f) std::copy(ref[f].begin(), ref[f].end(), refflat.begin() + f * N);
    }
    Ver vb("baseline_non_dsm_kernel"), vd("dsm_implemented_kernel");
    vb.want = c.run != 2;
    vd.want = c.run != 1;
    vb.L = Lb;
    vd.L = Ld;
    std::vector<CellT> outb;
    if (vb.want) {
        if (!prep(vb, kbase, Lb, d)) vb.skipped = true;
        else {
            time_version(vb, c, reset, make_run(kbase, Lb));
            outb = fetch();
            if (do_ref) set_check(vb, vb.cpu, compare(outb.data(), refflat.data(), (long long)(NF * N), pr.rtol, pr.atol));
            else vb.cpu = "skipped (check=0, or too big for check=1; check=2 forces it)";
        }
    }
    if (vd.want) {
        if (!prep(vd, kdsm, Ld, d)) vd.skipped = true;
        else {
            time_version(vd, c, reset, make_run(kdsm, Ld));
            std::vector<CellT> outd = fetch();
            if (do_ref) set_check(vd, vd.cpu, compare(outd.data(), refflat.data(), (long long)(NF * N), pr.rtol, pr.atol));
            else vd.cpu = "skipped (check=0, or too big for check=1; check=2 forces it)";
            if (!outb.empty()) set_check(vd, vd.pair, compare(outd.data(), outb.data(), (long long)(NF * N), pr.pair_rtol, pr.pair_atol));
        }
    }
    return report(c, vb, vd);
}
// ===== END STENCIL2D FRAMEWORK =====
