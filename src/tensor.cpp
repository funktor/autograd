/**
 * tensor.cpp - raw-pointer tensor primitives used by the autograd graph.
 *
 * Conventions used throughout this file:
 *  - Tensors are dense float32, stored row-major (C order).
 *  - A Tensor owns `shape` and `values`, both allocated with new[]; release
 *    them with delete_tensor(). Functions returning a Tensor return a freshly
 *    allocated one that the caller owns.
 *  - Binary element-wise ops use NumPy-style broadcasting (trailing dims
 *    are aligned; a dim of size 1 is stretched).
 *  - Most kernels are parallelised with OpenMP (omp_set_num_threads + parallel for).
 *  - Argument checks are assert()s, so they vanish when built with -DNDEBUG.
 */
#include "autograd.h"

/**
 * Total number of elements of a tensor (product of all dims).
 *
 * @param a tensor whose shape is inspected
 * @return product of shape[0..num_dims); 1 for a 0-d tensor
 */
uint32_t get_total_shape(const Tensor &a) {
    uint32_t n = 1;
    for (uint32_t i = 0; i < a.num_dims; i++) n *= a.shape[i];
    return n;
}


/**
 * Number of elements spanned by only the first `first_k_dims` dimensions.
 *
 * @param a tensor
 * @param first_k_dims number of leading dims to multiply, 0 <= k <= a.num_dims
 * @return product of shape[0..first_k_dims)
 */
uint32_t get_total_shape(const Tensor &a, const uint32_t first_k_dims) {
    assert((first_k_dims >= 0 && first_k_dims <= a.num_dims) && "Invalid value for first_k_dims.");
    uint32_t n = 1;
    for (uint32_t i = 0; i < first_k_dims; i++) n *= a.shape[i];
    return n;
}


/**
 * Convert a flat (row-major) offset into a multi-dimensional index.
 *
 * @param a tensor providing the shape
 * @param idx flat offset in [0, get_total_shape(a))
 * @return new[]-allocated array of a.num_dims indices; caller must delete[] it
 */
uint32_t *get_indices(const Tensor &a, const uint32_t idx) {
    uint32_t *indices = new uint32_t[a.num_dims];
    uint32_t n = get_total_shape(a);

    assert((idx >= 0 && idx < n) && "Invalid value for idx.");

    uint32_t m = n;
    uint32_t k = 0;
    uint32_t h = idx;

    // Peel off one dimension at a time: m is the stride of dim k, h the remaining offset.
    while (k < a.num_dims) {
        m = m/a.shape[k];
        uint32_t u = h/m;
        indices[k] = u;
        h = h % m;
        k++;
    }

    return indices;
}


/**
 * Inverse of get_indices(): multi-dimensional index -> flat row-major offset.
 *
 * @param a tensor providing the shape
 * @param indices a.num_dims indices, one per dimension
 * @return flat offset into a.values
 */
uint32_t get_flat_index(const Tensor &a, uint32_t *indices) {
    uint32_t n = get_total_shape(a);
    uint32_t m = n;
    uint32_t index = 0;
    uint32_t i = 0;

    while (i < a.num_dims) {
        m /= a.shape[i];
        index += indices[i++]*m;
    }

    return index;
}


/**
 * Flat offset of `indices` in the tensor obtained by removing dimension `exclude_axis` from a.
 *
 * @param a tensor providing the shape
 * @param indices a.num_dims indices (the entry at exclude_axis is ignored)
 * @param exclude_axis dimension to drop, < a.num_dims
 * @return flat offset in the reduced (num_dims-1) tensor
 */
uint32_t get_flat_index(const Tensor &a, uint32_t *indices, const uint32_t exclude_axis) {
    assert(exclude_axis < a.num_dims && "Invalid value for exclude_axis.");

    Tensor b;
    b.num_dims = a.num_dims-1;
    b.shape = new uint32_t[b.num_dims];
    uint32_t *b_indices = new uint32_t[b.num_dims];

    uint32_t j = 0;
    for (uint32_t i = 0; i < a.num_dims; i++) {
        if (i != exclude_axis) {
            b.shape[j] = a.shape[i];
            b_indices[j++] = indices[i];
        }
    }

    uint32_t res = get_flat_index(b, b_indices);

    delete[] b.shape;
    delete[] b_indices;

    return res;
}


/**
 * Map an index of a broadcast result back to an index of a (possibly smaller) operand.
 *
 * Dimensions are aligned from the right; missing leading dims get index 0.
 *
 * @param a operand being broadcast
 * @param out_indices index into the broadcast result
 * @param out_dim number of dims of the broadcast result
 * @return new[]-allocated array of out_dim indices (size-1 dims map to 0); caller must delete[] it
 */
uint32_t *adjust_indices(const Tensor &a, uint32_t *out_indices, const uint32_t out_dim) {
    uint32_t *indices = new uint32_t[out_dim];

    int32_t i = a.num_dims-1;
    int32_t j = out_dim-1;

    while (i >= 0 && j >= 0) {
        assert((out_indices[j] < a.shape[i] || a.shape[i] == 1) && "Invalid indices encountered in adjust_indices.");
        if (out_indices[j] < a.shape[i]) indices[j] = out_indices[j];
        else indices[j] = 0;
        i--;
        j--;
    }

    while (j >= 0) indices[j--] = 0;
    return indices;
}


/**
 * Check whether two tensors have identical rank and dimensions.
 *
 * @param a first tensor
 * @param b second tensor
 * @return true if the shapes are equal
 */
bool is_same_shape(const Tensor &a, const Tensor &b) {
    bool out = (a.num_dims == b.num_dims);
    if (!out) return out;

    for (uint32_t i = 0; i < a.num_dims; i++) out &= (a.shape[i] == b.shape[i]);
    return out;
}


/**
 * Swap two axes of a tensor (generalised transpose), returning a copy.
 *
 * @param a input tensor
 * @param axis_a first axis
 * @param axis_b second axis
 * @return new tensor with shape[axis_a] and shape[axis_b] exchanged
 */
Tensor transpose(const Tensor &a, const uint32_t axis_a, const uint32_t axis_b) {
    assert((axis_a < a.num_dims && axis_b < a.num_dims) && "Invalid axes values provided for transpose.");

    Tensor b;
    b.num_dims = a.num_dims;
    b.shape = new uint32_t[b.num_dims];

    for (uint32_t i = 0; i < a.num_dims; i++) b.shape[i] = a.shape[i];

    b.shape[axis_a] = a.shape[axis_b];
    b.shape[axis_b] = a.shape[axis_a];

    uint32_t n = get_total_shape(a);
    b.values = new float[n];

    omp_set_num_threads(8);
    #pragma omp parallel for shared(a, b)
    for (uint32_t i = 0; i < n; i++) {
        uint32_t *indices = get_indices(a, i);
        uint32_t h = indices[axis_a];
        indices[axis_a] = indices[axis_b];
        indices[axis_b] = h;
        uint32_t idx = get_flat_index(b, indices);
        b.values[idx] = a.values[i];
        delete[] indices;
    }

    return b;
}


/**
 * Generalised dot product / matrix multiplication.
 *
 * Cases: 1-D . 1-D -> scalar (stored in .scalar), N-D . 1-D -> contracts the last axis of a,
 * N-D . M-D -> contracts the last axis of a with the second-to-last axis of b.
 *
 * @param a left operand
 * @param b right operand
 * @return new tensor; its shape is a.shape[:-1] + b.shape[:-2] + b.shape[-1:]
 */
Tensor dotp(const Tensor &a, const Tensor &b) {
    assert((a.num_dims > 0 && b.num_dims > 0) && "Invalid shapes for dot product.");

    // Case 1: vector . vector -> scalar result (0-d tensor, value kept in c.scalar).
    if (a.num_dims == 1 && b.num_dims == 1) {
        assert(a.shape[0] == b.shape[0] && "Invalid shapes for dot product of 1-D vectors.");

        Tensor c;
        c.num_dims = 0;
        c.shape = new uint32_t[0];
        c.values = new float[0];
        c.scalar = 0.0;
        for (uint32_t i = 0; i < a.shape[0]; i++) c.scalar += a.values[i]*b.values[i];
        return c;
    }
    // Case 2: matrix/tensor . vector -> contract a's last axis with the vector.
    else if (a.num_dims > 1 && b.num_dims == 1) {
        assert(a.shape[a.num_dims-1] == b.shape[0] && "Invalid shapes for dot product where b is 1-D vector.");

        Tensor c;
        c.num_dims = a.num_dims - 1;
        c.shape = new uint32_t[c.num_dims];
        for (uint32_t i = 0; i < c.num_dims; i++) c.shape[i] = a.shape[i];

        uint32_t n = get_total_shape(c);
        c.values = new float[n];

        omp_set_num_threads(1);
        #pragma omp parallel for shared(a, b, c)
        for (uint32_t i = 0; i < n; i++) {
            float res = 0.0;
            for (uint32_t j = 0; j < b.shape[0]; j++) res += a.values[i*b.shape[0] + j]*b.values[j];
            c.values[i] = res;
        }

        return c;
    }

    assert(a.shape[a.num_dims-1] == b.shape[b.num_dims-2] && "Invalid shapes for dot product with a_dim > 1 and b_dim > 1.");

    // Case 3: general N-D . M-D. Transpose b so the contracted axis is contiguous in memory.
    Tensor b_t = transpose(b, b.num_dims-1, b.num_dims-2);

    Tensor c;
    c.num_dims = a.num_dims + b_t.num_dims - 2;
    c.shape = new uint32_t[c.num_dims];
    for (uint32_t i = 0; i < a.num_dims-1; i++) c.shape[i] = a.shape[i];
    for (uint32_t i = 0; i < b_t.num_dims-1; i++) c.shape[a.num_dims+i-1] = b_t.shape[i];

    uint32_t n = get_total_shape(c);
    c.values = new float[n];

    // n0: rows of a (all but last dim); p0: columns of b; m0: contracted length.
    uint32_t n0 = get_total_shape(a, a.num_dims-1);
    uint32_t p0 = get_total_shape(b_t, b_t.num_dims-1);
    uint32_t m0 = a.shape[a.num_dims-1];

    omp_set_num_threads(8);
    #pragma omp parallel for shared(a, b_t, c)
    for (uint32_t i = 0; i < n0; i++) {
        for (uint32_t j = 0; j < p0; j++) {
            float res = 0.0;
            for (uint32_t k = 0; k < m0; k++) res += a.values[i*m0+k]*b_t.values[j*m0+k];
            c.values[i*p0+j] = res;
        }
    }

    delete_tensor(b_t);
    return c;
}


/**
 * Dot product applied independently to each slice along the leading (batch) axis.
 *
 * @param a left operand, shape (B, ...)
 * @param b right operand, shape (B, ...)
 * @return new tensor with shape (B, <per-sample result shape>)
 */
Tensor batched_dotp(const Tensor &a, const Tensor &b) {
    assert(a.shape[0] == b.shape[0] && "Tensors a and b have different batch dimensions.");

    Tensor out;
    bool out_init = false;

    for (uint32_t i = 0; i < a.shape[0]; i++) {
        Tensor a_new, b_new;

        a_new.num_dims = a.num_dims-1;
        a_new.shape = new uint32_t[a_new.num_dims];
        for (uint32_t j = 1; j < a.num_dims; j++) a_new.shape[j-1] = a.shape[j];
        uint32_t n = get_total_shape(a_new);
        a_new.values = new float[n];
        for (uint32_t j = 0; j < n; j++) a_new.values[j] = a.values[i*n+j];

        b_new.num_dims = b.num_dims-1;
        b_new.shape = new uint32_t[b_new.num_dims];
        for (uint32_t j = 1; j < b.num_dims; j++) b_new.shape[j-1] = b.shape[j];
        n = get_total_shape(b_new);
        b_new.values = new float[n];
        for (uint32_t j = 0; j < n; j++) b_new.values[j] = b.values[i*n+j];

        Tensor c = dotp(a_new, b_new);
        uint32_t m = get_total_shape(c);

        if (!out_init) {
            out_init = true;
            out.num_dims = c.num_dims;
            out.shape = new uint32_t[out.num_dims];
            for (uint32_t j = 0; j < out.num_dims; j++) out.shape[j] = c.shape[j];
            n = get_total_shape(out);
            out.values = new float[n*a.shape[0]];
        }

        for (uint32_t j = 0; j < m; j++) out.values[i*m+j] = c.values[j];

        delete_tensor(a_new);
        delete_tensor(b_new);
        delete_tensor(c);
    }

    return out;
}


/**
 * Build a 'broadcast shape' for a: left-pad a's shape with 1s up to c's rank.
 *
 * Only the shape is meaningful; free it with delete[] result.shape (not delete_tensor).
 *
 * @param a tensor to expand
 * @param c tensor whose rank to match (rank(a) <= rank(c))
 * @return tensor whose `shape` is allocated but `values` is left unset
 */
Tensor expand_shape(const Tensor &a, const Tensor &c) {
    assert(a.num_dims <= c.num_dims && "Tensor a should have lower or equal dimensions than c.");
    Tensor a_new;
    a_new.num_dims = c.num_dims;
    a_new.shape = new uint32_t[a_new.num_dims];

    int32_t i = a.num_dims-1;
    int32_t k = c.num_dims-1;

    while (i >= 0 && k >= 0) a_new.shape[k--] = a.shape[i--];
    while (k >= 0) a_new.shape[k--] = 1;

    return a_new;
}


/**
 * Element-wise binary op with NumPy-style broadcasting.
 *
 * Division adds 1e-8 to the denominator to avoid division by zero.
 *
 * @param a left operand
 * @param b right operand
 * @param op one of "+", "-", "*", "/" (anything else behaves like "+")
 * @return new tensor holding the broadcast result
 */
Tensor op_tensor(const Tensor &a, const Tensor &b, const std::string op) {
    Tensor c;
    c.num_dims = max(a.num_dims, b.num_dims);
    c.shape = new uint32_t[c.num_dims];

    int32_t i = a.num_dims-1;
    int32_t j = b.num_dims-1;
    int32_t k = c.num_dims-1;

    // Walk both shapes from the right; each result dim is the larger (non-1) of the pair.
    while (i >= 0 && j >= 0) {
        assert((a.shape[i] == b.shape[j] || a.shape[i] == 1 || b.shape[j] == 1) && "Incompatible shapes for summation.");
        c.shape[k--] = max(a.shape[i--], b.shape[j--]);
    }

    while (i >= 0) c.shape[k--] = a.shape[i--];
    while (j >= 0) c.shape[k--] = b.shape[j--];

    uint32_t n = get_total_shape(c);
    c.values = new float[n];

    Tensor a_new = expand_shape(a, c);
    Tensor b_new = expand_shape(b, c);

    omp_set_num_threads(8);
    #pragma omp parallel for shared(a, b, c, a_new, b_new)
    // For every output element, find the matching (broadcast) element of a and b.
    for (uint32_t i = 0; i < n; i++) {
        uint32_t *indices = get_indices(c, i);
        uint32_t *a_indices = adjust_indices(a, indices, c.num_dims);
        uint32_t *b_indices = adjust_indices(b, indices, c.num_dims);
        uint32_t a_index = get_flat_index(a_new, a_indices);
        uint32_t b_index = get_flat_index(b_new, b_indices);

        if (op == "+") c.values[i] = a.values[a_index] + b.values[b_index];
        else if (op == "-") c.values[i] = a.values[a_index] - b.values[b_index];
        else if (op == "*") c.values[i] = a.values[a_index] * b.values[b_index];
        else if (op == "/") c.values[i] = a.values[a_index] / (b.values[b_index] + 1.0e-8);
        else c.values[i] = a.values[a_index] + b.values[b_index];

        delete[] indices;
        delete[] a_indices;
        delete[] b_indices;
    }

    delete[] a_new.shape;
    delete[] b_new.shape;

    return c;
}


/**
 * Element-wise a + b (broadcasting).
 *
 * @param a left operand
 * @param b right operand
 * @return new tensor
 */
Tensor add(const Tensor &a, const Tensor &b) {
    return op_tensor(a, b, "+");
}


/**
 * Element-wise a - b (broadcasting).
 *
 * @param a left operand
 * @param b right operand
 * @return new tensor
 */
Tensor subtract(const Tensor &a, const Tensor &b) {
    return op_tensor(a, b, "-");
}


/**
 * Element-wise (Hadamard) product a * b (broadcasting).
 *
 * @param a left operand
 * @param b right operand
 * @return new tensor
 */
Tensor mul(const Tensor &a, const Tensor &b) {
    return op_tensor(a, b, "*");
}


/**
 * Element-wise a / (b + 1e-8) (broadcasting).
 *
 * @param a numerator
 * @param b denominator
 * @return new tensor
 */
Tensor div(const Tensor &a, const Tensor &b) {
    return op_tensor(a, b, "/");
}


/**
 * Numerically stable softmax along one axis.
 *
 * The axis is moved to the end (transpose), reduced, then moved back.
 * Subtracting the per-row max before exp() avoids overflow.
 *
 * @param a input logits
 * @param axis axis to normalise over
 * @return new tensor, same shape as a; entries sum to 1 along `axis`
 */
Tensor softmax(const Tensor &a, const uint32_t axis) {
    assert(axis < a.num_dims && "Invalid value for axis in softmax.");
    Tensor b;
    if (axis < a.num_dims-1) b = transpose(a, axis, a.num_dims-1);
    else b = a;

    Tensor out;
    out.num_dims = b.num_dims;
    out.shape = new uint32_t[out.num_dims];
    for (uint32_t i = 0; i < out.num_dims; i++) out.shape[i] = b.shape[i];
    uint32_t n = get_total_shape(b);
    out.values = new float[n];

    omp_set_num_threads(8);
    #pragma omp parallel for shared(b, out)
    for (uint32_t i = 0; i < n; i++) out.values[i] = b.values[i];

    uint32_t p = b.shape[b.num_dims-1];
    uint32_t m = get_total_shape(b)/p;

    // Pass 1: per-row maximum (for numerical stability).
    float *max_values = new float[m];

    omp_set_num_threads(8);
    #pragma omp parallel for shared(b, max_values)
    for (uint32_t i = 0; i < m; i++) {
        max_values[i] = -1.0e300;
        for (uint32_t j = 0; j < p; j++) max_values[i] = max(max_values[i], b.values[i*p + j]);
    }

    // Pass 2: exponentiate (shifted by the row max) and accumulate the row sums.
    float *sum_values = new float[m];

    omp_set_num_threads(8);
    #pragma omp parallel for shared(b, max_values, sum_values, out)
    for (uint32_t i = 0; i < m; i++) {
        sum_values[i] = 0.0;
        for (uint32_t j = 0; j < p; j++) {
            out.values[i*p + j] = exp(b.values[i*p + j]-max_values[i]);
            sum_values[i] += out.values[i*p + j];
        }
    }

    omp_set_num_threads(8);
    #pragma omp parallel for shared(sum_values, out)
    for (uint32_t i = 0; i < m; i++) {
        for (uint32_t j = 0; j < p; j++) out.values[i*p + j] /= sum_values[i];
    }

    // Pass 3 (divide by the row sum) is done above; release the scratch buffers.
    delete[] max_values;
    delete[] sum_values;

    if (axis < a.num_dims-1) {
        delete_tensor(b);
        return transpose(out, axis, out.num_dims-1);
    }

    return out;
}


/**
 * Leaky ReLU: x if x > 0 else alpha * x.
 *
 * @param a input
 * @param alpha slope for negative inputs
 * @return new tensor, same shape as a
 */
Tensor leakyrelu(const Tensor &a, const float alpha) {
    Tensor out;
    out.num_dims = a.num_dims;
    out.shape = new uint32_t[out.num_dims];
    for (uint32_t i = 0; i < out.num_dims; i++) out.shape[i] = a.shape[i];
    uint32_t n = get_total_shape(a);
    out.values = new float[n];

    omp_set_num_threads(8);
    #pragma omp parallel for shared(a, out)
    for (uint32_t i = 0; i < n; i++) out.values[i] = (a.values[i] > 0)?a.values[i]:(alpha*a.values[i]);

    return out;
}


/**
 * Per-sample mean-squared-error *sum* over all non-batch elements.
 *
 * Note: this is the sum of squared errors per sample (not divided by the feature count).
 *
 * @param pred predictions, shape (B, ...)
 * @param actual targets, same shape as pred
 * @return tensor of shape (B, 1): sum_j (pred-actual)^2 for each sample
 */
Tensor mse(const Tensor &pred, const Tensor &actual) {
    assert(is_same_shape(pred, actual) && "Tensor shapes unequal in MSE.");
    Tensor out;
    out.num_dims = 2;
    out.shape = new uint32_t[2];
    out.shape[0] = pred.shape[0];
    out.shape[1] = 1;
    out.values = new float[pred.shape[0]];
    uint32_t m = get_total_shape(pred)/pred.shape[0];

    omp_set_num_threads(8);
    #pragma omp parallel for shared(pred, out, actual)
    for (uint32_t i = 0; i < pred.shape[0]; i++) {
        out.values[i] = 0.0;
        for (uint32_t j = 0; j < m; j++) {
            out.values[i] += (pred.values[i*m+j]-actual.values[i*m+j])*(pred.values[i*m+j]-actual.values[i*m+j]);
        }
    }

    return out;
}


/**
 * Per-sample categorical cross-entropy: -sum_j actual_j * log(pred_j + 1e-8).
 *
 * @param pred predicted probabilities, shape (B, C)
 * @param actual one-hot / target distribution, same shape
 * @return tensor of shape (B, 1)
 */
Tensor cat_cross_ent(const Tensor &pred, const Tensor &actual) {
    assert(is_same_shape(pred, actual) && "Tensor shapes unequal in MSE.");
    Tensor out;
    out.num_dims = 2;
    out.shape = new uint32_t[2];
    out.shape[0] = pred.shape[0];
    out.shape[1] = 1;
    out.values = new float[pred.shape[0]];
    uint32_t m = get_total_shape(pred)/pred.shape[0];

    omp_set_num_threads(1);
    #pragma omp parallel for shared(pred, out, actual)
    for (uint32_t i = 0; i < pred.shape[0]; i++) {
        out.values[i] = 0.0;
        for (uint32_t j = 0; j < m; j++) {
            out.values[i] += -actual.values[i*m+j]*log(pred.values[i*m+j] + 1.0e-8);
        }
    }

    return out;
}


/**
 * Per-sample binary cross-entropy summed over features.
 *
 * A 1e-8 epsilon is added inside each log() to avoid log(0).
 *
 * @param pred predicted probabilities in (0, 1), shape (B, ...)
 * @param actual 0/1 targets, same shape
 * @return tensor of shape (B, 1)
 */
Tensor bin_cross_ent(const Tensor &pred, const Tensor &actual) {
    assert(is_same_shape(pred, actual) && "Tensor shapes unequal in MSE.");
    Tensor out;
    out.num_dims = 2;
    out.shape = new uint32_t[2];
    out.shape[0] = pred.shape[0];
    out.shape[1] = 1;
    out.values = new float[pred.shape[0]];
    uint32_t m = get_total_shape(pred)/pred.shape[0];

    omp_set_num_threads(1);
    #pragma omp parallel for shared(pred, out, actual)
    for (uint32_t i = 0; i < pred.shape[0]; i++) {
        out.values[i] = 0.0;
        for (uint32_t j = 0; j < m; j++) {
            out.values[i] += -actual.values[i*m+j]*log(pred.values[i*m+j] + 1.0e-8)-(1.0-actual.values[i*m+j])*log(1.0-pred.values[i*m+j] + 1.0e-8);
        }
    }

    return out;
}


/**
 * Multiply every element by a scalar constant.
 *
 * @param a input
 * @param constant scalar multiplier
 * @return new tensor, same shape as a
 */
Tensor mul_constant(const Tensor &a, const float constant) {
    Tensor out;
    out.num_dims = a.num_dims;
    out.shape = new uint32_t[out.num_dims];
    for (uint32_t i = 0; i < out.num_dims; i++) out.shape[i] = a.shape[i];
    uint32_t n = get_total_shape(out);
    out.values = new float[n];

    omp_set_num_threads(8);
    #pragma omp parallel for shared(a, out)
    for (uint32_t i = 0; i < n; i++) out.values[i] = constant*a.values[i];

    return out;
}


/**
 * Mean of a tensor along one axis (that axis is removed).
 *
 * For axis < last the axis is first transposed to the end; the temporary is freed.
 *
 * @param a input tensor
 * @param axis axis to average over
 * @return new tensor with num_dims-1 dimensions
 */
Tensor axis_mean(const Tensor &a, const uint32_t axis) {
    Tensor b;
    if (axis < a.num_dims-1) b = transpose(a, axis, a.num_dims-1);
    else b = a;

    Tensor out;
    out.num_dims = b.num_dims-1;
    out.shape = new uint32_t[out.num_dims];
    for (uint32_t i = 0; i < b.num_dims-1; i++) out.shape[i] = b.shape[i];

    uint32_t n = get_total_shape(out);
    out.values = new float[n];

    omp_set_num_threads(8);
    #pragma omp parallel for shared(b, out)
    for (uint32_t i = 0; i < n; i++) {
        out.values[i] = 0.0;
        for (uint32_t j = 0; j < b.shape[b.num_dims-1]; j++) {
            uint32_t idx = i*b.shape[b.num_dims-1] + j;
            out.values[i] += b.values[idx]/b.shape[b.num_dims-1];
        }
    }

    if (axis < a.num_dims-1) delete_tensor(b);
    return out;
}


/**
 * Deep-copy a tensor's shape (and optionally its values).
 *
 * @param a tensor to copy
 * @param init_zero if true the copy's values are zero instead of a's values
 * @return new tensor with the same shape as a
 */
Tensor copy_tensor(const Tensor &a, const bool init_zero) {
    Tensor b;
    b.num_dims = a.num_dims;
    b.shape = new uint32_t[b.num_dims];
    for (uint32_t i = 0; i < b.num_dims; i++) b.shape[i] = a.shape[i];
    uint32_t n = get_total_shape(b);
    b.values = new float[n];

    omp_set_num_threads(1);
    #pragma omp parallel for shared(a, b)
    for (uint32_t i = 0; i < n; i++) b.values[i] = (init_zero)?0.0:a.values[i];
    return b;
}


/**
 * Element-wise a ** power.
 *
 * @param a base tensor (must be > 0 where power < 0)
 * @param power exponent
 * @return new tensor, same shape as a
 */
Tensor power(const Tensor &a, const float power) {
    Tensor out;
    out.num_dims = a.num_dims;
    out.shape = new uint32_t[out.num_dims];
    for (uint32_t i = 0; i < out.num_dims; i++) out.shape[i] = a.shape[i];
    uint32_t n = get_total_shape(a);
    out.values = new float[n];

    omp_set_num_threads(1);
    #pragma omp parallel for shared(a, out)
    for (uint32_t i = 0; i < n; i++) {
        assert((power >= 0 || (a.values[i] > 0)) && "Invalid values for base and power encountered.");
        out.values[i] = pow(a.values[i], power);
    }

    return out;
}


/**
 * Allocate n samples from the standard normal distribution N(0, 1).
 *
 * Seeded from std::random_device, so results differ between runs.
 *
 * @param n number of samples
 * @return new[]-allocated float array of length n; caller must delete[] it
 */
float *get_random_normal(const uint32_t n) {
    float *out = new float[n];
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<double> dist(0.0, 1.0);

    for (uint32_t i = 0; i < n; i++) out[i] = dist(gen);

    return out;
}

/**
 * Create a tensor that owns a deep copy of the given shape and values.
 *
 * @param shape array of num_dims dimension sizes (copied)
 * @param values prod(shape) floats in row-major order (copied)
 * @param num_dims rank of the tensor
 * @return new tensor; free it with delete_tensor()
 */
Tensor create_tensor_from_values(const uint32_t *shape, const float *values, const uint32_t num_dims) {
    Tensor out;
    out.num_dims = num_dims;
    out.shape = new uint32_t[out.num_dims];
    for (uint32_t i = 0; i < out.num_dims; i++) out.shape[i] = shape[i];

    uint32_t n = get_total_shape(out);
    out.values = new float[n];
    for (uint32_t i = 0; i < n; i++) out.values[i] = values[i];

    return out;
}

/**
 * Release the memory owned by a tensor (shape and values arrays).
 *
 * Only use on tensors whose buffers were allocated with new[].
 *
 * @param tensor tensor to free; its pointers are dangling afterwards
 */
void delete_tensor(Tensor &tensor) {
    delete[] tensor.shape;
    delete[] tensor.values;
}


/**
 * Recursively format a tensor as a nested, NumPy-like bracketed string.
 *
 * @param a tensor to print
 * @param indices scratch vector holding the index prefix chosen so far
 * @param dim dimension currently being expanded
 * @return formatted text for the sub-array rooted at `indices`
 */
std::string get_array_print(const Tensor &a, vector<uint32_t> &indices, const uint32_t dim) {
    if (dim == a.num_dims) {
        uint32_t b = get_flat_index(a, indices.data());
        return to_string(a.values[b]);
    }

    std::string out;
    for (uint32_t j = 0; j < 2*dim; j++) out += " ";
    out += "[";
    if (dim < a.num_dims-1) out += "\n";
    for (uint32_t i = 0; i < a.shape[dim]; i++) {
        indices.push_back(i);
        std::string h = get_array_print(a, indices, dim+1);
        indices.pop_back();
        if (dim == a.num_dims-1) {
            if (i == a.shape[dim]-1) out += h;
            else out += h + ",";
        }
        else {
            if (i == a.shape[dim]-1) out += h;
            else out += h + ",\n";
        }
    }
    if (dim < a.num_dims-1) {
        out += "\n";
        for (uint32_t j = 0; j < 2*dim; j++) out += " ";
    }
    out += "]";
    return out;
}


/**
 * Print a tensor (or the scalar of a 0-d tensor) to stdout followed by a blank line.
 *
 * @param a tensor to print
 */
void print_tensor(const Tensor &a) {
    if (a.num_dims == 0) std::cout << a.scalar;
    else {
        vector<uint32_t> indices;
        std::string out = get_array_print(a, indices, 0);
        std::cout << out;
    }

    std::cout << std::endl << std::endl;
}


// int main(int argc, char* argv[]) {
//     Tensor a, b;

//     a.num_dims = 2;
//     a.shape = new uint32_t[2];
//     a.shape[0] = 5;
//     a.shape[1] = 3;
//     a.values = get_random_normal(a.shape[0]*a.shape[1]);

//     b.num_dims = 2;
//     b.shape = new uint32_t[2];
//     b.shape[0] = 10;
//     b.shape[1] = 3;
//     b.values = get_random_normal(b.shape[0]*b.shape[1]);

//     print_tensor(a);
//     std::cout << std::endl;
//     print_tensor(b);
//     std::cout << std::endl;

//     Tensor d = transpose(b, 0, 1);
//     print_tensor(d);
//     std::cout << std::endl;

//     Tensor c = dotp(a, d);
//     print_tensor(c);
//     std::cout << std::endl;

//     return 0;
// }
