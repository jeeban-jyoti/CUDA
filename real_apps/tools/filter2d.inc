// ===== BEGIN FILTER2D FRAMEWORK =====
// Single-pass 2-D image filter with a halo, shared by the image apps
// (edit tools/filter2d.inc, then run tools/sync_harness.py).
// The app defines before this block: InT (input pixel), OutT (output pixel),
// OutS and OUT_K (OutT is OUT_K scalars of type OutS, for the checks), FBC
// (0: zero outside the image, 1: clamp to the edge), and
//   struct Op { int R;                                         // halo radius
//               size_t scratch_bytes(int tx, int ty) const;    // extra smem
//               __device__ void tile(const FCtx& t) const;     // all threads
//               OutT ref(const InT* img, int nx, int ny, int y, int x) const; };
// tile() computes the tile's outputs from t.at(ly, lx) (ly in [-R, ty+R),
// lx in [-R, tx+R)) and writes them with t.put(); it may use t.scratch and
// __syncthreads().
//
// Baseline (no clusters): each block loads its tile plus an R-wide halo from
// global memory (neighbouring blocks load the same halo pixels again).
// DSM: each block loads only its own tile; halo pixels that belong to another
// block of the cluster are copied from that block's shared memory
// (cluster.map_shared_rank).  Only the halo at the cluster edge comes from
// global memory.
struct FCtx;

struct FKP {
    const InT* in;
    OutT* out;
    int nx, ny, tx, ty;
    Op op;
};

__host__ __device__ __forceinline__ InT fget(const InT* img, int nx, int ny, int y, int x) {
    if (FBC == 1) {
        y = y < 0 ? 0 : (y >= ny ? ny - 1 : y);
        x = x < 0 ? 0 : (x >= nx ? nx - 1 : x);
    } else if (y < 0 || y >= ny || x < 0 || x >= nx) {
        return InT{};
    }
    return img[(size_t)y * nx + x];
}

struct FCtx {
    const InT* s;  // tile with halo: pixel (by0+ly, bx0+lx) at s[(ly+R)*W + lx+R]
    int W;
    unsigned char* scratch;
    int bx0, by0, tx, ty, nx, ny, R;
    OutT* out;
    __device__ __forceinline__ InT at(int ly, int lx) const { return s[(ly + R) * W + lx + R]; }
    __device__ __forceinline__ void put(int ly, int lx, OutT v) const {
        const int gy = by0 + ly, gx = bx0 + lx;
        if (gy < ny && gx < nx) out[(size_t)gy * nx + gx] = v;
    }
};

__host__ __device__ __forceinline__ size_t f_align16(size_t b) { return (b + 15) & ~(size_t)15; }
__host__ __device__ __forceinline__ size_t f_tile_bytes(int tx, int ty, int R) {
    return f_align16((size_t)(tx + 2 * R) * (ty + 2 * R) * sizeof(InT));
}

// (ly, lx) of ring cell i around a tx x ty tile (local coords, -R based)
__device__ __forceinline__ void f_ring(int i, int tx, int ty, int R, int& ly, int& lx) {
    const int W = tx + 2 * R, nTop = R * W;
    if (i < nTop) { ly = i / W - R; lx = i % W - R; }
    else if (i < 2 * nTop) { const int j = i - nTop; ly = ty + j / W; lx = j % W - R; }
    else {
        const int j = i - 2 * nTop, nSide = ty * R, side = j / nSide, k = j % nSide;
        ly = k / R;
        lx = side == 0 ? k % R - R : tx + k % R;
    }
}

__device__ __forceinline__ void filter_base(const FKP& p) {
    const int R = p.op.R, W = p.tx + 2 * R, H = p.ty + 2 * R;
    InT* s = reinterpret_cast<InT*>(SMEM);
    const int bx0 = blockIdx.x * p.tx, by0 = blockIdx.y * p.ty;
    for (int ly = threadIdx.y; ly < H; ly += blockDim.y)
        for (int lx = threadIdx.x; lx < W; lx += blockDim.x)
            s[ly * W + lx] = fget(p.in, p.nx, p.ny, by0 + ly - R, bx0 + lx - R);
    __syncthreads();
    FCtx t{s, W, SMEM + f_tile_bytes(p.tx, p.ty, R), bx0, by0, p.tx, p.ty, p.nx, p.ny, R, p.out};
    p.op.tile(t);
}

__device__ __forceinline__ void filter_dsm(const FKP& p) {
    cg::cluster_group cl = cg::this_cluster();
    const dim3 cd = cl.dim_blocks(), ci = cl.block_index();
    const int R = p.op.R, W = p.tx + 2 * R;
    InT* s = reinterpret_cast<InT*>(SMEM);
    const int bx0 = blockIdx.x * p.tx, by0 = blockIdx.y * p.ty;
    const int cx0 = (blockIdx.x - ci.x) * p.tx, cy0 = (blockIdx.y - ci.y) * p.ty;
    const int cw = cd.x * p.tx, ch = cd.y * p.ty;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x, nthr = blockDim.x * blockDim.y;
    const int nring = 2 * R * W + 2 * p.ty * R;
    // own tile from global memory
    for (int ly = threadIdx.y; ly < p.ty; ly += blockDim.y)
        for (int lx = threadIdx.x; lx < p.tx; lx += blockDim.x)
            s[(ly + R) * W + lx + R] = fget(p.in, p.nx, p.ny, by0 + ly, bx0 + lx);
    // halo pixels outside the cluster's tiles (or outside the image) from global memory
    for (int i = tid; i < nring; i += nthr) {
        int ly, lx;
        f_ring(i, p.tx, p.ty, R, ly, lx);
        const int gy = by0 + ly, gx = bx0 + lx;
        const bool in_cluster = gx >= cx0 && gx < cx0 + cw && gy >= cy0 && gy < cy0 + ch && gx < p.nx && gy < p.ny;
        if (!in_cluster) s[(ly + R) * W + lx + R] = fget(p.in, p.nx, p.ny, gy, gx);
    }
    cl.sync();  // every block's tile is in its shared memory
    for (int i = tid; i < nring; i += nthr) {
        int ly, lx;
        f_ring(i, p.tx, p.ty, R, ly, lx);
        const int gy = by0 + ly, gx = bx0 + lx;
        const bool in_cluster = gx >= cx0 && gx < cx0 + cw && gy >= cy0 && gy < cy0 + ch && gx < p.nx && gy < p.ny;
        if (in_cluster) {
            const int ix = (gx - cx0) / p.tx, iy = (gy - cy0) / p.ty;
            const int rly = gy - (cy0 + iy * p.ty), rlx = gx - (cx0 + ix * p.tx);
            const InT* rs = cl.map_shared_rank(s, ix + iy * cd.x);
            s[(ly + R) * W + lx + R] = rs[(rly + R) * W + rlx + R];
        }
    }
    __syncthreads();
    FCtx t{s, W, SMEM + f_tile_bytes(p.tx, p.ty, R), bx0, by0, p.tx, p.ty, p.nx, p.ny, R, p.out};
    p.op.tile(t);
    cl.sync();  // neighbours may still be copying from our tile
}

struct FilterProblem {
    std::vector<InT> img;
    double rtol = 0, atol = 0;  // CPU reference tolerance per output scalar (0, 0 = exact)
    double pair_rtol = 1e-6;     // baseline vs DSM (same arithmetic, so near-exact)
};

static int filter_main(const Cfg& c, const Dev& d, const Op& op, const FilterProblem& pr,
                       void (*kbase)(const FKP), void (*kdsm)(const FKP)) {
    if (c.nx < 1 || c.ny < 1 || c.nx * c.ny > (1LL << 31)) return bad_config("nx, ny >= 1 and nx*ny <= 2^31");
    if (c.tile_x < 1 || c.tile_y < 1) return bad_config("tile_x, tile_y >= 1");
    if (c.tile_x < op.R || c.tile_y < op.R) return bad_config("tile_x and tile_y must be >= the radius (%d)", op.R);
    if (c.bx < 1 || c.by < 1 || c.bx * c.by > 1024 || (c.bx * c.by) % 32) return bad_config("bx*by must be a multiple of 32 and <= 1024");
    if (!valid_cluster(c.cluster) || c.cshape < 0 || c.cshape > 2) return bad_config("cluster 1/2/4/8/16, cshape 0..2");
    const int nx = (int)c.nx, ny = (int)c.ny, tx = (int)c.tile_x, ty = (int)c.tile_y, R = op.R;
    const size_t N = (size_t)nx * ny;
    const dim3 cd = cluster_dims(c.cluster, c.cshape);
    Launch Lb, Ld;
    Lb.block = Ld.block = dim3((unsigned)c.bx, (unsigned)c.by);
    Lb.grid = dim3((unsigned)cdiv(nx, tx), (unsigned)cdiv(ny, ty));
    Ld.grid = dim3(round_up(Lb.grid.x, cd.x), round_up(Lb.grid.y, cd.y));
    Ld.cluster = cd;
    Ld.use_cluster = true;
    Lb.smem = Ld.smem = f_tile_bytes(tx, ty, R) + op.scratch_bytes(tx, ty);
    printf("filter: radius %d, tile %dx%d (+halo %dx%d), cluster %ux%u covers %ux%u pixels\n", R, tx, ty, tx + 2 * R,
           ty + 2 * R, cd.x, cd.y, cd.x * tx, cd.y * ty);
    const double bytes = (double)N * (sizeof(InT) + sizeof(OutT));
    if (!fits_device(bytes)) return no_fit("image", bytes);
    // CPU reference: all pixels, or a sample of 65536 for big images with check=1
    const double cost = (double)N * (2 * R + 1) * (2 * R + 1);
    std::vector<long long> pix;
    if (c.check == 2 || (c.check == 1 && cost <= 1.5e9)) pix = sample_indices((long long)N, (long long)N, 1);
    else if (c.check == 1) pix = sample_indices((long long)N, 65536, (uint64_t)c.seed);
    std::vector<OutS> refs;
    std::vector<long long> sidx;
    for (long long q : pix) {
        const OutT v = op.ref(pr.img.data(), nx, ny, (int)(q / nx), (int)(q % nx));
        const OutS* vs = reinterpret_cast<const OutS*>(&v);
        for (int k = 0; k < OUT_K; ++k) {
            refs.push_back(vs[k]);
            sidx.push_back(q * OUT_K + k);
        }
    }
    DBuf<InT> din(N);
    DBuf<OutT> dout(N);
    din.up(pr.img);
    auto reset = [&] { dout.zero(); };
    auto runner = [&](void (*k)(const FKP), const Launch& L) {
        return [&, k, L] {
            FKP p{din.p, dout.p, nx, ny, tx, ty, op};
            launch(L, k, p);
            return 1;
        };
    };
    Ver vb("baseline_non_dsm_kernel"), vd("dsm_implemented_kernel");
    vb.want = c.run != 2;
    vd.want = c.run != 1;
    vb.L = Lb;
    vd.L = Ld;
    std::vector<OutT> ob;
    auto cpu_check = [&](Ver& v, const std::vector<OutT>& o) {
        if (pix.empty()) { v.cpu = "skipped (check=0)"; return; }
        const OutS* os = reinterpret_cast<const OutS*>(o.data());
        set_check(v, v.cpu, compare(os, refs.data(), (long long)refs.size(), pr.rtol, pr.atol, sidx.data()));
        if (pix.size() < N) v.cpu += " [sampled pixels]";
    };
    if (vb.want) {
        if (!prep(vb, kbase, Lb, d)) vb.skipped = true;
        else {
            time_version(vb, c, reset, runner(kbase, Lb));
            ob = dout.down();
            cpu_check(vb, ob);
        }
    }
    if (vd.want) {
        if (!prep(vd, kdsm, Ld, d)) vd.skipped = true;
        else {
            time_version(vd, c, reset, runner(kdsm, Ld));
            std::vector<OutT> od = dout.down();
            cpu_check(vd, od);
            if (!ob.empty())
                set_check(vd, vd.pair, compare(reinterpret_cast<const OutS*>(od.data()), reinterpret_cast<const OutS*>(ob.data()),
                                               (long long)(N * OUT_K), pr.pair_rtol, 0.0));
        }
    }
    return report(c, vb, vd);
}
// ===== END FILTER2D FRAMEWORK =====
