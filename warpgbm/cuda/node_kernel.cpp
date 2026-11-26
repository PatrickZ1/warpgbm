#include <torch/extension.h>
#include <vector>

// Declare the functions from the .cu files

void launch_histogram_level(
    const at::Tensor &bins, const at::Tensor &grads, const at::Tensor &hess,
    const at::Tensor &row_weight, const at::Tensor &order, const at::Tensor &seg_start,
    const at::Tensor &seg_len, const at::Tensor &seg_slot, const at::Tensor &tile_offset,
    const at::Tensor &seg_era0, const at::Tensor &feature_indices, const at::Tensor &era_indices,
    at::Tensor &hist, const at::Tensor &scales, int64_t max_tiles, int tile_rows, int64_t window,
    const c10::optional<at::Tensor> &bins_rm, const c10::optional<at::Tensor> &vals_sorted,
    const c10::optional<at::Tensor> &era_sorted);

void launch_gather_row_major(const at::Tensor &bins_fm, const at::Tensor &feat, at::Tensor &out);

void launch_count_keys(const at::Tensor &keys, at::Tensor &counts);

std::vector<int64_t> histogram_plan(int64_t W, int64_t B, int64_t C, int64_t F);

void launch_node_sums(
    const at::Tensor &node_of_row, const at::Tensor &grads, const at::Tensor &hess,
    const at::Tensor &row_weight, at::Tensor &sums, const at::Tensor &scales, int tile_rows);

void launch_sibling_subtract(at::Tensor &hist, const at::Tensor &parent, const at::Tensor &left_built,
                             const at::Tensor &split);

void launch_level_split(
    const at::Tensor &hist, const at::Tensor &node_active, const at::Tensor &scales,
    const c10::optional<at::Tensor> &mono_req, float min_child_weight, float min_sum_hessian,
    float eps, int K, bool has_nan, bool node_rule, at::Tensor &gain, at::Tensor &agree,
    const c10::optional<at::Tensor> &mono_ok);

void launch_select_split(
    const at::Tensor &gain, const at::Tensor &agree, const c10::optional<at::Tensor> &mono_ok,
    const at::Tensor &node_active, float min_split_gain, bool use_agreement, at::Tensor &best);

void launch_winner_era_gain(
    const at::Tensor &hist, const at::Tensor &node_active, const at::Tensor &best,
    const at::Tensor &scales, float min_child_weight, float min_sum_hessian, float eps, int K,
    bool has_nan, bool node_rule, at::Tensor &best_gain, at::Tensor &best_era_gain);

void launch_bin_matrix_kernel(
    at::Tensor X,           // [N, F] float32
    at::Tensor bin_edges,   // [F, E] float32
    at::Tensor bin_indices, // [N, F] int8
    int nan_bin);

void launch_bins_to_feature_major(
    const at::Tensor &src, at::Tensor &dst, int64_t r0, int64_t map_from, int64_t map_to,
    const c10::optional<at::Tensor> &stats);

void launch_bins_map(at::Tensor &t, int64_t map_from, int64_t map_to, const c10::optional<at::Tensor> &stats);

void predict_with_forest(
    const at::Tensor &bins, int64_t row_stride, int64_t feat_stride, int64_t num_rows,
    const at::Tensor &nodes, const at::Tensor &values, const at::Tensor &meta, const at::Tensor &lr,
    const c10::optional<at::Tensor> &cols, int64_t K, const c10::optional<at::Tensor> &init,
    const at::Tensor &base, int nan_bin, const at::Tensor &ckpt,
    const c10::optional<at::Tensor> &out, const c10::optional<at::Tensor> &acc_out);

// Bindings
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("histogram_level", &launch_histogram_level, "Histograms of the nodes of a tree level (CUDA)");
    m.def("histogram_plan", &histogram_plan, "(use_shared, chunk, FG, shared bytes) of the histogram kernel for an era window");
    m.def("count_keys", &launch_count_keys, "counts[k] += occurrences of k in keys (CUDA)");
    m.def("gather_row_major", &launch_gather_row_major, "Row-major [N, F_pad] bins of selected features (CUDA)");
    m.def("node_sums", &launch_node_sums, "Gradient / hessian / weight totals per node (CUDA)");
    m.def("sibling_subtract", &launch_sibling_subtract, "Sibling histograms: parent - built child (CUDA)");
    m.def("level_split", &launch_level_split, "Split candidates of the nodes of a tree level (CUDA)");
    m.def("select_split", &launch_select_split, "Best split per node (CUDA)");
    m.def("winner_era_gain", &launch_winner_era_gain, "Per-era gains of the chosen splits (CUDA)");
    m.def("bin_matrix", &launch_bin_matrix_kernel, "Quantile binning of a feature matrix (CUDA)");
    m.def("bins_to_feature_major", &launch_bins_to_feature_major, "Row block of [n, F] int8 bins into feature-major [F, N] (CUDA)");
    m.def("bins_map", &launch_bins_map, "In-place map of one bin value with min / max statistics (CUDA)");
    m.def("predict_forest", &predict_with_forest, "Predictions of a forest block with checkpoints and carried sums (CUDA)");
}
