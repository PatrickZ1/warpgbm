#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>

// SM count of the current device (the caller's guard has set it). Uses the CUDA runtime API
// rather than ATen's cached device properties, so that no ATen CUDA header (which pulls in the
// cuBLAS / cuSPARSE / cuSOLVER headers) is needed.
static int64_t sm_count() {
    int device = 0;
    C10_CUDA_CHECK(cudaGetDevice(&device));
    int count = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device));
    return count;
}

// Bins a whole row-major feature matrix in one launch: bin = index of the first edge > x, i.e. the
// number of edges <= x for sorted edges; NaN -> nan_bin
__global__ void bin_matrix_kernel(
    const float *__restrict__ X,         // [N, F]
    const float *__restrict__ bin_edges, // [F, E], sorted per row
    int8_t *__restrict__ bin_indices,    // [N, F]
    int64_t total,                       // N * F
    int F,
    int E,
    int nan_bin)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
    {
        const float val = X[idx];

        // Missing values get their own dedicated bin
        if (isnan(val))
        {
            bin_indices[idx] = static_cast<int8_t>(nan_bin);
            continue;
        }

        const float *edges = bin_edges + (idx % F) * E;
        int bin = 0;
        // Linear scan over the edges of this feature
        while (bin < E && val >= edges[bin])
        {
            ++bin;
        }

        bin_indices[idx] = static_cast<int8_t>(bin);
    }
}

// C++ launcher for calling from Python
void launch_bin_matrix_kernel(
    at::Tensor X,           // [N, F] float32
    at::Tensor bin_edges,   // [F, E] float32
    at::Tensor bin_indices, // [N, F] int8, output
    int nan_bin)
{
    // Run on the tensors' device and the current stream of that device, independent of the
    // caller's current device
    const c10::cuda::OptionalCUDAGuard guard(device_of(X));
    TORCH_CHECK(X.is_cuda() && bin_edges.device() == X.device() && bin_indices.device() == X.device(),
                "X, bin_edges and bin_indices must be on the same CUDA device");
    TORCH_CHECK(X.dim() == 2 && X.scalar_type() == at::kFloat && X.is_contiguous(),
                "X must be a contiguous 2-D float32 tensor");
    TORCH_CHECK(bin_edges.dim() == 2 && bin_edges.scalar_type() == at::kFloat && bin_edges.is_contiguous(),
                "bin_edges must be a contiguous 2-D float32 tensor");
    TORCH_CHECK(bin_indices.scalar_type() == at::kChar && bin_indices.is_contiguous() &&
                    bin_indices.sizes() == X.sizes(),
                "bin_indices must be a contiguous int8 tensor shaped like X");

    const int64_t N = X.size(0);
    const int F = static_cast<int>(X.size(1));
    const int E = static_cast<int>(bin_edges.size(1));
    TORCH_CHECK(bin_edges.size(0) == F, "bin_edges must have one row per feature (", F, "), got ", bin_edges.size(0));
    TORCH_CHECK(E <= 127 && nan_bin >= -128 && nan_bin <= 127, "bin indices must fit int8");

    const int64_t total = N * F;
    if (total == 0)
        return;

    const int threads = 256;
    const int64_t max_blocks =
        sm_count() * 32;
    const int blocks = static_cast<int>(std::min((total + threads - 1) / threads, max_blocks));

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    bin_matrix_kernel<<<blocks, threads, 0, stream>>>(
        X.data_ptr<float>(),
        bin_edges.data_ptr<float>(),
        bin_indices.data_ptr<int8_t>(),
        total,
        F,
        E,
        nan_bin);

    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "WarpGBM binning kernel failed: ", cudaGetErrorString(err));
}

// ─── Feature-major bins ─────────────────────────────────────────────────────────
// Training reads one feature at a time, so the bins are stored feature-major [F, N]. These
// kernels write a row block of [n, F] bins into dst[:, r0 : r0 + n] (tiled transpose through
// shared memory: coalesced reads and writes), or map bins in place, replacing map_from by map_to
// (pre-binned MISSING_BIN -> NaN bin; disabled if map_from == map_to), and record the min / max of
// the values before mapping in stats[0] / stats[1] (range check of pre-binned input).

#define TP_TILE 32
#define TP_ROWS 8

__device__ __forceinline__ void block_minmax(int lo, int hi, int *__restrict__ stats)
{
    __shared__ int s_lo, s_hi;
    if (threadIdx.x == 0 && threadIdx.y == 0)
    {
        s_lo = 127;
        s_hi = -128;
    }
    __syncthreads();
    atomicMin(&s_lo, lo);
    atomicMax(&s_hi, hi);
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0)
    {
        atomicMin(&stats[0], s_lo);
        atomicMax(&stats[1], s_hi);
    }
}

__global__ void bins_transpose_kernel(
    const int8_t *__restrict__ src, // [n, F]
    int8_t *__restrict__ dst,       // [F, N]
    int64_t n, int F, int64_t N, int64_t r0, int map_from, int map_to,
    int *__restrict__ stats)
{
    __shared__ int8_t tile[TP_TILE][TP_TILE + 4];
    const int64_t row0 = static_cast<int64_t>(blockIdx.x) * TP_TILE;
    const int f0 = blockIdx.y * TP_TILE;
    int lo = 127, hi = -128;
    // Read: threadIdx.x over features (consecutive bytes of a row)
    for (int j = threadIdx.y; j < TP_TILE; j += TP_ROWS)
    {
        const int64_t r = row0 + j;
        const int f = f0 + threadIdx.x;
        if (r < n && f < F)
        {
            int v = src[r * F + f];
            lo = min(lo, v);
            hi = max(hi, v);
            if (v == map_from)
                v = map_to;
            tile[j][threadIdx.x] = static_cast<int8_t>(v);
        }
    }
    __syncthreads();
    // Write: threadIdx.x over rows (consecutive bytes of a feature)
    for (int j = threadIdx.y; j < TP_TILE; j += TP_ROWS)
    {
        const int f = f0 + j;
        const int64_t r = row0 + threadIdx.x;
        if (r < n && f < F)
            dst[static_cast<int64_t>(f) * N + r0 + r] = tile[threadIdx.x][j];
    }
    if (stats)
        block_minmax(lo, hi, stats);
}

__global__ void bins_map_kernel(int8_t *__restrict__ t, int64_t total, int map_from, int map_to,
                                int *__restrict__ stats)
{
    int lo = 127, hi = -128;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride)
    {
        const int v = t[i];
        lo = min(lo, v);
        hi = max(hi, v);
        if (v == map_from && map_from != map_to)
            t[i] = static_cast<int8_t>(map_to);
    }
    if (stats)
        block_minmax(lo, hi, stats);
}

void launch_bins_to_feature_major(
    const at::Tensor &src, // [n, F] int8 (row block)
    at::Tensor &dst,       // [F, N] int8
    int64_t r0, int64_t map_from, int64_t map_to,
    const c10::optional<at::Tensor> &stats) // [2] int32 (min, max) or None
{
    const c10::cuda::OptionalCUDAGuard guard(device_of(dst));
    TORCH_CHECK(src.is_cuda() && src.device() == dst.device(), "src and dst must be on the same CUDA device");
    TORCH_CHECK(src.dim() == 2 && src.scalar_type() == at::kChar && src.is_contiguous(), "src must be a contiguous [n, F] int8 tensor");
    TORCH_CHECK(dst.dim() == 2 && dst.scalar_type() == at::kChar && dst.is_contiguous(), "dst must be a contiguous [F, N] int8 tensor");
    const int64_t n = src.size(0);
    const int F = static_cast<int>(src.size(1));
    const int64_t N = dst.size(1);
    TORCH_CHECK(dst.size(0) == F && r0 >= 0 && r0 + n <= N, "row block does not fit into dst");
    TORCH_CHECK(F <= 65535 * TP_TILE, "too many features");
    int *st = nullptr;
    if (stats.has_value())
    {
        TORCH_CHECK(stats->scalar_type() == at::kInt && stats->numel() == 2 && stats->device() == dst.device(), "stats must be int32 [2]");
        st = stats->data_ptr<int>();
    }
    if (n == 0 || F == 0)
        return;
    dim3 grid(static_cast<unsigned int>((n + TP_TILE - 1) / TP_TILE), (F + TP_TILE - 1) / TP_TILE);
    dim3 block(TP_TILE, TP_ROWS);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    bins_transpose_kernel<<<grid, block, 0, stream>>>(
        src.data_ptr<int8_t>(), dst.data_ptr<int8_t>(), n, F, N, r0,
        static_cast<int>(map_from), static_cast<int>(map_to), st);
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "WarpGBM transpose kernel failed: ", cudaGetErrorString(err));
}

void launch_bins_map(at::Tensor &t, int64_t map_from, int64_t map_to, const c10::optional<at::Tensor> &stats)
{
    const c10::cuda::OptionalCUDAGuard guard(device_of(t));
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kChar && t.is_contiguous(), "t must be a contiguous int8 CUDA tensor");
    int *st = nullptr;
    if (stats.has_value())
    {
        TORCH_CHECK(stats->scalar_type() == at::kInt && stats->numel() == 2 && stats->device() == t.device(), "stats must be int32 [2]");
        st = stats->data_ptr<int>();
    }
    const int64_t total = t.numel();
    if (total == 0)
        return;
    const int threads = 256;
    const int64_t max_blocks = sm_count() * 16;
    const int blocks = static_cast<int>(std::min((total + threads - 1) / threads, max_blocks));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    bins_map_kernel<<<blocks, threads, 0, stream>>>(t.data_ptr<int8_t>(), total, static_cast<int>(map_from),
                                                    static_cast<int>(map_to), st);
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "WarpGBM bins map kernel failed: ", cudaGetErrorString(err));
}
