#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <cfloat>

// Split finding for all nodes of a tree level.
//
// Histograms are [slots, F, E, B, C]: B bins, either Bv = B value bins (the fit data has no
// missing values) or Bv = B - 1 value bins followed by one NaN bin (has_nan), and C = K + Kh + 1
// channels [grad | hess | count] (Kh = 0: the hessian of every output is the count channel).
// int64 histograms hold fixed-point values (see histogram_kernel.cu) and are converted with the
// inverse scales; float32 histograms are used as they are.
//
// Split candidates per (era, feature): n_cand = Bv without a NaN bin, else 2 * Bv:
//   c in [0, Bv)      : left = value bins <= c,                NaN goes right
//   c in [Bv, 2 * Bv) : left = value bins <= c - Bv + NaN bin, NaN goes left (has_nan only)
// The gain of a candidate is the sum over outputs k of the usual second-order gain; outputs whose
// hessian sum on either side is below min_sum_hessian do not contribute. The direction is
// +1 if every contributing output has left leaf > right leaf, -1 if every contributing output has
// left leaf <= right leaf, and 0 otherwise (or for invalid candidates).

template <typename T>
struct HistValue;

// Histogram values as float: int64 fixed point times the inverse (power-of-two) scale, which
// rounds once; float histograms as they are
__device__ __forceinline__ float hist_value(long long v, float inv_scale) { return __ll2float_rn(v) * inv_scale; }
__device__ __forceinline__ float hist_value(float v, float) { return v; }

// Histogram values of era e of one (node, feature) [B, C] -> prefix sums over bins of every
// channel, pre[b * C + c] (lanes lane0 … of a group of nl lanes take the channels). Every channel
// is summed serially in bin order, so the values do not depend on the lane layout.
template <typename T>
__device__ __forceinline__ void era_prefix(
    const T *__restrict__ h, float *__restrict__ pre, int B, int C, int K, int Kh,
    const float *__restrict__ scales, int lane, int nl)
{
    for (int c = lane; c < C; c += nl)
    {
        const float inv = sizeof(T) == 8 ? 1.0f / (c < K ? scales[0] : (c < K + Kh ? scales[1] : scales[2])) : 1.0f;
        float run = 0.0f;
        for (int b = 0; b < B; ++b)
        {
            run += hist_value(h[b * C + c], inv);
            pre[b * C + c] = run;
        }
    }
}

struct SplitParams
{
    int B, Bv, C, K, Kh;
    bool has_nan;   // the last bin is the NaN bin (else every bin is a value bin)
    bool node_rule; // empty bins are decided on the node (sum over eras), see below
    float min_child_weight, min_sum_hessian, eps;
};

// Per-era gain and direction of candidate (t, nan_left) from the era's prefix sums pre.
// bin_ok: node-level rule result (only used with node_rule).
//
// Empty bins: a threshold t whose bin is empty produces the same partition as t - 1 (and
// NaN-left without NaNs the same as NaN-right), so such thresholds are not candidates. With
// node_rule = false (2.9 behaviour, empty_bin_rule="era") this is decided per era: an era where
// bin t is empty gives the candidate gain 0 and direction 0, although the era is split exactly as
// at t - 1. With node_rule = true (empty_bin_rule="node") it is decided once on the node (all eras
// together) and every era of a valid candidate contributes its gain and direction. Prefix sums
// (and float subtraction in fast mode) may leave noise in empty bins, hence the relative epsilon.
__device__ __forceinline__ void eval_candidate(
    const float *__restrict__ pre, int t, int nan_left, const SplitParams &p, bool bin_ok,
    float &gain, float &dir)
{
    const int C = p.C, K = p.K, Kh = p.Kh, Bv = p.Bv, B = p.B;
    const int cnt = C - 1;
    const float C_total = pre[(B - 1) * C + cnt];
    const float C_lt = pre[t * C + cnt];
    const float C_nan = p.has_nan ? C_total - pre[(Bv - 1) * C + cnt] : 0.0f;
    const float c_t = t > 0 ? C_lt - pre[(t - 1) * C + cnt] : C_lt;
    const float cl = nan_left ? C_lt + C_nan : C_lt;
    const float cr = C_total - cl;
    const float empty_eps = 1e-6f * fabsf(C_total);
    bool valid = (cl >= p.min_child_weight) && (cr >= p.min_child_weight) && (cl > empty_eps) && (cr > empty_eps);
    if (p.node_rule)
        valid = valid && bin_ok;
    else
        valid = valid && (c_t > empty_eps) && !(nan_left && C_nan <= empty_eps);

    gain = 0.0f;
    dir = 0.0f;
    if (!valid)
        return;
    bool conflict = false;
    for (int k = 0; k < K; ++k)
    {
        const int hc = Kh > 0 ? K + k : cnt;
        const float G_total = pre[(B - 1) * C + k];
        const float H_total = pre[(B - 1) * C + hc];
        float G_L = pre[t * C + k];
        float H_L = pre[t * C + hc];
        if (nan_left)
        {
            G_L += G_total - pre[(Bv - 1) * C + k];
            H_L += H_total - pre[(Bv - 1) * C + hc];
        }
        const float G_R = G_total - G_L;
        const float H_R = H_total - H_L;

        if (H_L < p.min_sum_hessian || H_R < p.min_sum_hessian)
            continue;

        gain += (G_L * G_L) / (H_L + p.eps)
              + (G_R * G_R) / (H_R + p.eps)
              - (G_total * G_total) / (H_total + p.eps);

        const float left_val = G_L / (H_L + p.eps);
        const float right_val = G_R / (H_R + p.eps);
        const float d = (left_val > right_val) ? 1.0f : -1.0f;
        if (dir == 0.0f)
            dir = d;
        else if (dir != d)
            conflict = true;
    }
    if (conflict)
        dir = 0.0f;
}

// Node-level empty-bin rule: node_cnt[b] = count of bin b summed over eras (serially, in era
// order: deterministic), then ok[cand] for every candidate. Threads of the block take the bins.
template <typename T>
__device__ void node_bin_ok(
    const T *__restrict__ hf, int E, const SplitParams &p, const float *__restrict__ scales,
    float *__restrict__ node_cnt, uint8_t *__restrict__ ok, int n_cand)
{
    const int cnt = p.C - 1;
    const float inv = sizeof(T) == 8 ? 1.0f / scales[2] : 1.0f;
    for (int b = threadIdx.x; b < p.B; b += blockDim.x)
    {
        float tot = 0.0f;
        for (int e = 0; e < E; ++e)
            tot += hist_value(hf[(static_cast<int64_t>(e) * p.B + b) * p.C + cnt], inv);
        node_cnt[b] = tot;
    }
    __syncthreads();
    float total = 0.0f;
    for (int b = 0; b < p.B; ++b)
        total += node_cnt[b];
    const float empty_eps = 1e-6f * fabsf(total);
    for (int cand = threadIdx.x; cand < n_cand; cand += blockDim.x)
    {
        const int nan_left = cand >= p.Bv;
        const int t = cand - nan_left * p.Bv;
        const bool nan_ok = !nan_left || (p.has_nan && node_cnt[p.B - 1] > empty_eps);
        ok[cand] = (node_cnt[t] > empty_eps && nan_ok) ? 1 : 0;
    }
    __syncthreads();
}


// One block per (feature, node slot). The block's lanes form NG groups of G lanes
// (G = min(32, next_pow2(n_cand))); group g handles eras g, g + NG, …: it builds the era's prefix
// sums in its own shared buffer (lanes over channels) and evaluates the candidates (lane l of the
// group takes candidates l, l + G, …). Per-group sums over eras are then reduced in group order,
// so the result is deterministic. Writes
//   gain    [slots, F, n_cand]  mean gain over eras
//   agree   [slots, F, n_cand]  |mean direction| over eras
//   mono_ok [slots, F, n_cand]  direction == required direction in every era (if mono_req)
template <typename T>
__global__ void level_split_kernel(
    const T *__restrict__ hist,
    const uint8_t *__restrict__ node_active, // [slots]
    float *__restrict__ prefix_scratch,      // [slots, F, NG, B, C] when the prefixes do not fit in shared memory
    bool use_shared,
    int F, int E, int n_cand, int G, int CPL,
    SplitParams p,
    const float *__restrict__ scales, // [3] fixed-point scales (int64 histograms)
    const int8_t *__restrict__ mono_req, // [F] required direction per feature or nullptr
    float *__restrict__ gain_out,
    float *__restrict__ agree_out,
    uint8_t *__restrict__ mono_ok_out)
{
    const int f = blockIdx.x;
    const int slot = blockIdx.y;
    if (!node_active[slot])
        return;
    const int B = p.B, C = p.C;
    // G <= 32: groups of G lanes within warps; G > 32: one group of the whole block (many
    // candidates: one thread per candidate, eras one after the other)
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const bool wide = G > 32;
    const int gpw = wide ? 0 : 32 / G;
    const int NG = wide ? 1 : (blockDim.x >> 5) * gpw;
    const int grp = wide ? 0 : warp * gpw + lane / G;
    const int gl = wide ? threadIdx.x : lane % G;
    const int64_t node_feat = static_cast<int64_t>(slot) * F + f;
    const T *hf = hist + node_feat * E * B * C;

    // Shared memory: reductions [NG, n_cand] (gain, dir, mono), node bin counts [B], node ok
    // [n_cand], then the prefix buffers [NG, B, C] (if use_shared)
    extern __shared__ unsigned char shraw[];
    float *red_gain = reinterpret_cast<float *>(shraw);
    float *red_dir = red_gain + NG * n_cand;
    int *red_mono = reinterpret_cast<int *>(red_dir + NG * n_cand);
    float *node_cnt = reinterpret_cast<float *>(red_mono + NG * n_cand);
    uint8_t *bin_ok = reinterpret_cast<uint8_t *>(node_cnt + B);
    float *pre_base = reinterpret_cast<float *>(shraw + ((static_cast<size_t>(3 * NG * n_cand + B) * 4 + n_cand + 15) / 16) * 16);
    float *pre = use_shared ? pre_base + static_cast<int64_t>(grp) * B * C
                            : prefix_scratch + (node_feat * NG + grp) * B * C;

    if (p.node_rule)
        node_bin_ok(hf, E, p, scales, node_cnt, bin_ok, n_cand);

    const int8_t req = mono_req ? mono_req[f] : 0;
    // Every lane takes at most one candidate (G >= n_cand); sums over the group's eras
    const int cand = gl;
    const bool has_cand = cand < n_cand;
    const int nan_left = cand >= p.Bv;
    const int t = has_cand ? cand - nan_left * p.Bv : 0;
    const bool ok_node = (p.node_rule && has_cand) ? bin_ok[cand] != 0 : true;
    float gain_sum = 0.0f, dir_sum = 0.0f;
    bool mono_ok = true;

    for (int e0 = 0; e0 < E; e0 += NG) // uniform trip count within a warp (for __syncwarp)
    {
        const int e = e0 + grp;
        const bool has_era = e < E;
        if (has_era)
            era_prefix(hf + static_cast<int64_t>(e) * B * C, pre, B, C, p.K, p.Kh, scales, gl, G);
        if (wide)
            __syncthreads();
        else
            __syncwarp();
        if (has_era && has_cand)
        {
            float g, d;
            eval_candidate(pre, t, nan_left, p, ok_node, g, d);
            gain_sum += g;
            dir_sum += d;
            mono_ok = mono_ok && (req == 0 || d == static_cast<float>(req));
        }
        if (wide)
            __syncthreads();
        else
            __syncwarp();
    }
    if (NG == 1)
    {
        if (has_cand)
        {
            const int64_t o = node_feat * n_cand + cand;
            gain_out[o] = gain_sum / static_cast<float>(E);
            agree_out[o] = fabsf(dir_sum / static_cast<float>(E));
            if (mono_ok_out)
                mono_ok_out[o] = mono_ok ? 1 : 0;
        }
        return;
    }
    if (has_cand)
    {
        red_gain[grp * n_cand + cand] = gain_sum;
        red_dir[grp * n_cand + cand] = dir_sum;
        red_mono[grp * n_cand + cand] = mono_ok ? 1 : 0;
    }
    __syncthreads();
    for (int cand = threadIdx.x; cand < n_cand; cand += blockDim.x)
    {
        float g = 0.0f, d = 0.0f;
        int m = 1;
        for (int q = 0; q < NG; ++q)
        {
            g += red_gain[q * n_cand + cand];
            d += red_dir[q * n_cand + cand];
            m &= red_mono[q * n_cand + cand];
        }
        const int64_t o = node_feat * n_cand + cand;
        gain_out[o] = g / static_cast<float>(E);
        agree_out[o] = fabsf(d / static_cast<float>(E));
        if (mono_ok_out)
            mono_ok_out[o] = static_cast<uint8_t>(m);
    }
}

static int next_pow2_split(int v)
{
    int x = 1;
    while (x < v)
        x <<= 1;
    return x;
}

// Shared bytes of level_split_kernel with NG groups (prefix buffers included if with_prefix)
static int64_t split_shared_bytes(int NG, int n_cand, int B, int C, bool with_prefix)
{
    int64_t head = ((static_cast<int64_t>(3 * NG * n_cand + B) * 4 + n_cand + 15) / 16) * 16;
    return head + (with_prefix ? static_cast<int64_t>(NG) * B * C * 4 : 0);
}

static SplitParams make_params(int B, int C, int K, bool has_nan, bool node_rule,
                               float min_child_weight, float min_sum_hessian, float eps)
{
    SplitParams p;
    p.B = B;
    p.Bv = has_nan ? B - 1 : B;
    p.C = C;
    p.K = K;
    p.Kh = C - 1 - K;
    p.has_nan = has_nan;
    p.node_rule = node_rule;
    p.min_child_weight = min_child_weight;
    p.min_sum_hessian = min_sum_hessian;
    p.eps = eps;
    return p;
}

static int max_shared_split(int device)
{
    int max_shared = 0;
    cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlock, device);
    return max_shared;
}

void launch_level_split(
    const at::Tensor &hist,        // [slots, F, E, B, C] int64 or float32
    const at::Tensor &node_active, // [slots] uint8
    const at::Tensor &scales,      // [3] float32
    const c10::optional<at::Tensor> &mono_req, // [F] int8
    float min_child_weight,
    float min_sum_hessian,
    float eps,
    int K,
    bool has_nan,
    bool node_rule,
    at::Tensor &gain,     // [slots, F, n_cand]
    at::Tensor &agree,    // [slots, F, n_cand]
    const c10::optional<at::Tensor> &mono_ok) // [slots, F, n_cand] uint8
{
    const c10::cuda::OptionalCUDAGuard guard(device_of(hist));
    for (const at::Tensor *t : std::initializer_list<const at::Tensor *>{&node_active, &scales, &gain, &agree})
        TORCH_CHECK(hist.is_cuda() && t->device() == hist.device(), "split kernel tensors must be on the same CUDA device");
    TORCH_CHECK(hist.dim() == 5 && hist.is_contiguous(), "hist must be a contiguous [slots, F, E, B, C] tensor");
    const bool det = hist.scalar_type() == at::kLong;
    TORCH_CHECK(det || hist.scalar_type() == at::kFloat, "hist must be int64 or float32");
    TORCH_CHECK(node_active.scalar_type() == at::kByte, "node_active must be uint8");
    TORCH_CHECK(mono_req.has_value() == mono_ok.has_value(), "mono_req and mono_ok go together");

    const int slots = static_cast<int>(hist.size(0));
    const int F = static_cast<int>(hist.size(1));
    const int E = static_cast<int>(hist.size(2));
    const int B = static_cast<int>(hist.size(3));
    const int C = static_cast<int>(hist.size(4));
    const int Kh = C - 1 - K;
    TORCH_CHECK(Kh == 0 || Kh == K, "hist must have 2K + 1 or K + 1 channels");
    TORCH_CHECK(!has_nan || B >= 2, "a histogram with a NaN bin needs at least 2 bins");
    const int Bv = has_nan ? B - 1 : B;
    const int n_cand = has_nan ? 2 * Bv : Bv;
    TORCH_CHECK(gain.dim() == 3 && gain.size(2) == n_cand && agree.sizes() == gain.sizes(),
                "gain / agree must be [slots, F, n_cand]");
    TORCH_CHECK(n_cand <= 256, "too many split candidates per feature");
    TORCH_CHECK(slots <= 65535, "at most 65535 nodes per split launch");
    if (slots == 0 || F == 0 || E == 0)
        return;

    int device = 0;
    cudaGetDevice(&device);
    const int64_t max_shared = max_shared_split(device);
    // Up to 32 candidates: groups of G lanes per era (several eras in parallel); more: one
    // thread per candidate and one prefix buffer per block (shared memory and occupancy)
    const bool wide = n_cand > 32;
    const int G = wide ? ((n_cand + 31) / 32) * 32 : std::min(32, next_pow2_split(n_cand));
    const int CPL = 1;
    const int gpw = wide ? 0 : 32 / G;
    int warps = wide ? G / 32 : std::max(1, std::min(8, (E + gpw - 1) / gpw));
    while (!wide && warps > 1 && split_shared_bytes(warps * gpw, n_cand, B, C, true) > max_shared)
        --warps;
    const int NG = wide ? 1 : warps * gpw;
    const bool use_shared = split_shared_bytes(NG, n_cand, B, C, true) <= max_shared;
    const int64_t shared_bytes = split_shared_bytes(NG, n_cand, B, C, use_shared);
    TORCH_CHECK(shared_bytes <= max_shared, "split kernel needs too much shared memory");
    at::Tensor scratch;
    if (!use_shared)
        scratch = at::empty({slots, F, NG, B, C}, hist.options().dtype(at::kFloat));

    const SplitParams p = make_params(B, C, K, has_nan, node_rule, min_child_weight, min_sum_hessian, eps);
    dim3 grid(F, slots);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const int8_t *req = mono_req.has_value() ? mono_req->data_ptr<int8_t>() : nullptr;
    uint8_t *ok = mono_ok.has_value() ? mono_ok->data_ptr<uint8_t>() : nullptr;
    float *scr = use_shared ? nullptr : scratch.data_ptr<float>();
    if (det)
        level_split_kernel<long long><<<grid, warps * 32, shared_bytes, stream>>>(
            reinterpret_cast<const long long *>(hist.data_ptr<int64_t>()), node_active.data_ptr<uint8_t>(),
            scr, use_shared, F, E, n_cand, G, CPL, p, scales.data_ptr<float>(), req,
            gain.data_ptr<float>(), agree.data_ptr<float>(), ok);
    else
        level_split_kernel<float><<<grid, warps * 32, shared_bytes, stream>>>(
            hist.data_ptr<float>(), node_active.data_ptr<uint8_t>(),
            scr, use_shared, F, E, n_cand, G, CPL, p, scales.data_ptr<float>(), req,
            gain.data_ptr<float>(), agree.data_ptr<float>(), ok);

    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "WarpGBM split kernel failed: ", cudaGetErrorString(err));
}

// ─── Per-era gains of the chosen split ──────────────────────────────────────────
// One block per node slot: the per-era gains of best[slot] (recomputed from the histogram with
// the same code as level_split_kernel, so the values are those the split was chosen by) and their
// sum (serially in era order). Zeros for inactive nodes and nodes without a split.
template <typename T>
__global__ void winner_era_gain_kernel(
    const T *__restrict__ hist,
    const uint8_t *__restrict__ node_active,
    const int32_t *__restrict__ best,
    float *__restrict__ prefix_scratch, // [slots, warps, B, C] if the prefixes do not fit
    bool use_shared,
    int F, int E, int n_cand,
    SplitParams p,
    const float *__restrict__ scales,
    float *__restrict__ best_gain,     // [slots]
    float *__restrict__ best_era_gain) // [slots, E]
{
    const int slot = blockIdx.x;
    const int b = node_active[slot] ? best[slot] : -1;
    float *eg = best_era_gain + static_cast<int64_t>(slot) * E;
    if (b < 0)
    {
        for (int e = threadIdx.x; e < E; e += blockDim.x)
            eg[e] = 0.0f;
        if (threadIdx.x == 0)
            best_gain[slot] = 0.0f;
        return;
    }
    const int B = p.B, C = p.C;
    const int f = b / n_cand;
    const int cand = b - f * n_cand;
    const int nan_left = cand >= p.Bv;
    const int t = cand - nan_left * p.Bv;
    const T *hf = hist + (static_cast<int64_t>(slot) * F + f) * E * B * C;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;

    extern __shared__ unsigned char shraw[];
    float *node_cnt = reinterpret_cast<float *>(shraw);
    uint8_t *bin_ok = reinterpret_cast<uint8_t *>(node_cnt + B);
    float *pre_base = reinterpret_cast<float *>(shraw + ((static_cast<size_t>(B) * 4 + n_cand + 15) / 16) * 16);
    float *pre = use_shared ? pre_base + static_cast<int64_t>(warp) * B * C
                            : prefix_scratch + (static_cast<int64_t>(slot) * nwarps + warp) * B * C;
    if (p.node_rule)
        node_bin_ok(hf, E, p, scales, node_cnt, bin_ok, n_cand);
    const bool ok = p.node_rule ? bin_ok[cand] != 0 : true;

    for (int e0 = 0; e0 < E; e0 += nwarps)
    {
        const int e = e0 + warp;
        if (e < E)
            era_prefix(hf + static_cast<int64_t>(e) * B * C, pre, B, C, p.K, p.Kh, scales, lane, 32);
        __syncwarp();
        if (e < E && lane == 0)
        {
            float g, d;
            eval_candidate(pre, t, nan_left, p, ok, g, d);
            eg[e] = g;
        }
        __syncwarp();
    }
    __syncthreads();
    if (threadIdx.x == 0)
    {
        float total = 0.0f;
        for (int e = 0; e < E; ++e)
            total += eg[e];
        best_gain[slot] = total;
    }
}

void launch_winner_era_gain(
    const at::Tensor &hist,        // [slots, F, E, B, C]
    const at::Tensor &node_active, // [slots] uint8
    const at::Tensor &best,        // [slots] int32
    const at::Tensor &scales,      // [3]
    float min_child_weight,
    float min_sum_hessian,
    float eps,
    int K,
    bool has_nan,
    bool node_rule,
    at::Tensor &best_gain,      // [slots] float32
    at::Tensor &best_era_gain)  // [slots, E] float32
{
    const c10::cuda::OptionalCUDAGuard guard(device_of(hist));
    for (const at::Tensor *t : std::initializer_list<const at::Tensor *>{&node_active, &best, &scales, &best_gain, &best_era_gain})
        TORCH_CHECK(hist.is_cuda() && t->device() == hist.device(), "winner kernel tensors must be on the same CUDA device");
    TORCH_CHECK(hist.dim() == 5 && hist.is_contiguous(), "hist must be a contiguous [slots, F, E, B, C] tensor");
    const bool det = hist.scalar_type() == at::kLong;
    const int slots = static_cast<int>(hist.size(0));
    const int F = static_cast<int>(hist.size(1));
    const int E = static_cast<int>(hist.size(2));
    const int B = static_cast<int>(hist.size(3));
    const int C = static_cast<int>(hist.size(4));
    TORCH_CHECK(best_era_gain.dim() == 2 && best_era_gain.size(0) == slots && best_era_gain.size(1) == E,
                "best_era_gain must be [slots, E]");
    const int Bv = has_nan ? B - 1 : B;
    const int n_cand = has_nan ? 2 * Bv : Bv;
    if (slots == 0)
        return;
    int device = 0;
    cudaGetDevice(&device);
    const int64_t max_shared = max_shared_split(device);
    const int warps = std::max(1, std::min(8, E));
    const int64_t head = ((static_cast<int64_t>(B) * 4 + n_cand + 15) / 16) * 16;
    const bool use_shared = head + static_cast<int64_t>(warps) * B * C * 4 <= max_shared;
    const int64_t shared_bytes = use_shared ? head + static_cast<int64_t>(warps) * B * C * 4 : head;
    at::Tensor scratch;
    if (!use_shared)
        scratch = at::empty({slots, warps, B, C}, hist.options().dtype(at::kFloat));
    const SplitParams p = make_params(B, C, K, has_nan, node_rule, min_child_weight, min_sum_hessian, eps);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    float *scr = use_shared ? nullptr : scratch.data_ptr<float>();
    if (det)
        winner_era_gain_kernel<long long><<<slots, warps * 32, shared_bytes, stream>>>(
            reinterpret_cast<const long long *>(hist.data_ptr<int64_t>()), node_active.data_ptr<uint8_t>(),
            best.data_ptr<int32_t>(), scr, use_shared, F, E, n_cand, p, scales.data_ptr<float>(),
            best_gain.data_ptr<float>(), best_era_gain.data_ptr<float>());
    else
        winner_era_gain_kernel<float><<<slots, warps * 32, shared_bytes, stream>>>(
            hist.data_ptr<float>(), node_active.data_ptr<uint8_t>(),
            best.data_ptr<int32_t>(), scr, use_shared, F, E, n_cand, p, scales.data_ptr<float>(),
            best_gain.data_ptr<float>(), best_era_gain.data_ptr<float>());
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "WarpGBM winner kernel failed: ", cudaGetErrorString(err));
}

// ─── Best split per node ──────────────────────────────────────────────────────
// One block per node slot. With several eras, only candidates with the maximal directional
// agreement of the node qualify (computed over all candidates). A candidate qualifies if its
// gain exceeds min_split_gain and it satisfies the monotone constraints; the best is the first
// maximal gain in (feature, candidate) order. Writes best[slot] = feature * n_cand + candidate or
// -1 (the per-era gains of the best come from winner_era_gain_kernel).

__global__ void select_split_kernel(
    const float *__restrict__ gain,     // [slots, n]
    const float *__restrict__ agree,    // [slots, n]
    const uint8_t *__restrict__ mono_ok, // [slots, n] or nullptr
    const uint8_t *__restrict__ node_active,
    int n, bool use_agreement, float min_split_gain,
    int32_t *__restrict__ best) // [slots]
{
    const int slot = blockIdx.x;
    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    const int tid = threadIdx.x;
    if (!node_active[slot])
    {
        if (tid == 0)
            best[slot] = -1;
        return;
    }
    const float *g = gain + static_cast<int64_t>(slot) * n;
    const float *a = agree + static_cast<int64_t>(slot) * n;
    const uint8_t *m = mono_ok ? mono_ok + static_cast<int64_t>(slot) * n : nullptr;

    float max_agree = 0.0f;
    if (use_agreement)
    {
        float local = -FLT_MAX;
        for (int i = tid; i < n; i += blockDim.x)
            local = fmaxf(local, a[i]);
        s_val[tid] = local;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
        {
            if (tid < stride)
                s_val[tid] = fmaxf(s_val[tid], s_val[tid + stride]);
            __syncthreads();
        }
        max_agree = s_val[0];
        __syncthreads();
    }

    // Each thread scans its indices in increasing order, keeping the first maximum
    float bv = -INFINITY;
    int bi = -1;
    for (int i = tid; i < n; i += blockDim.x)
    {
        const float v = g[i];
        const bool ok = (v > min_split_gain) && (!use_agreement || a[i] == max_agree) && (!m || m[i]);
        if (ok && v > bv)
        {
            bv = v;
            bi = i;
        }
    }
    s_val[tid] = bv;
    s_idx[tid] = bi;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (tid < stride)
        {
            const float ov = s_val[tid + stride];
            const int oi = s_idx[tid + stride];
            if (oi >= 0 && (s_idx[tid] < 0 || ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])))
            {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0)
        best[slot] = s_idx[0];
}

void launch_select_split(
    const at::Tensor &gain,      // [slots, F, n_cand]
    const at::Tensor &agree,     // [slots, F, n_cand]
    const c10::optional<at::Tensor> &mono_ok,
    const at::Tensor &node_active,
    float min_split_gain,
    bool use_agreement,          // several eras
    at::Tensor &best)            // [slots] int32
{
    const c10::cuda::OptionalCUDAGuard guard(device_of(gain));
    for (const at::Tensor *t : std::initializer_list<const at::Tensor *>{&agree, &node_active, &best})
        TORCH_CHECK(gain.is_cuda() && t->device() == gain.device(), "select tensors must be on the same CUDA device");
    const int slots = static_cast<int>(gain.size(0));
    const int n = static_cast<int>(gain.size(1) * gain.size(2));
    if (slots == 0)
        return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    select_split_kernel<<<slots, 256, 0, stream>>>(
        gain.data_ptr<float>(), agree.data_ptr<float>(),
        mono_ok.has_value() ? mono_ok->data_ptr<uint8_t>() : nullptr,
        node_active.data_ptr<uint8_t>(), n, use_agreement, min_split_gain, best.data_ptr<int32_t>());
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "WarpGBM select kernel failed: ", cudaGetErrorString(err));
}
