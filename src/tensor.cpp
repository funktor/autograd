#include "autograd.h"

uint32_t get_total_shape(const Tensor &a) {
    uint32_t n = 1;
    for (uint32_t i = 0; i < a.num_dims; i++) n *= a.shape[i];
    return n;
}


uint32_t get_total_shape(const Tensor &a, const uint32_t first_k_dims) {
    assert((first_k_dims >= 0 && first_k_dims <= a.num_dims) && "Invalid value for first_k_dims.");
    uint32_t n = 1;
    for (uint32_t i = 0; i < first_k_dims; i++) n *= a.shape[i];
    return n;
}


uint32_t *get_indices(const Tensor &a, const uint32_t idx) {
    uint32_t *indices = new uint32_t[a.num_dims];
    uint32_t n = get_total_shape(a);

    assert((idx >= 0 && idx < n) && "Invalid value for idx.");

    uint32_t m = n;
    uint32_t k = 0;
    uint32_t h = idx;

    while (k < a.num_dims) {
        m = m/a.shape[k];
        uint32_t u = h/m;
        indices[k] = u;
        h = h % m;
        k++;
    }

    return indices;
}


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

    return get_flat_index(b, b_indices);
}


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


bool is_same_shape(const Tensor &a, const Tensor &b) {
    bool out = (a.num_dims == b.num_dims);
    if (!out) return out;

    for (uint32_t i = 0; i < a.num_dims; i++) out &= (a.shape[i] == b.shape[i]);
    return out;
}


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
    }

    return b;
}


Tensor dotp(const Tensor &a, const Tensor &b) {
    assert((a.num_dims > 0 && b.num_dims > 0) && "Invalid shapes for dot product.");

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

    Tensor b_t = transpose(b, b.num_dims-1, b.num_dims-2);

    Tensor c;
    c.num_dims = a.num_dims + b_t.num_dims - 2;
    c.shape = new uint32_t[c.num_dims];
    for (uint32_t i = 0; i < a.num_dims-1; i++) c.shape[i] = a.shape[i];
    for (uint32_t i = 0; i < b_t.num_dims-1; i++) c.shape[a.num_dims+i-1] = b_t.shape[i];

    uint32_t n = get_total_shape(c);
    c.values = new float[n];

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

    delete[] b_t.shape;
    delete[] b_t.values;

    return c;
}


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

        delete[] a_new.shape;
        delete[] a_new.values;

        delete[] b_new.shape;
        delete[] b_new.values;

        delete[] c.shape;
        delete[] c.values;
    }

    return out;
}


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


Tensor op_tensor(const Tensor &a, const Tensor &b, const std::string op) {
    Tensor c;
    c.num_dims = max(a.num_dims, b.num_dims);
    c.shape = new uint32_t[c.num_dims];

    int32_t i = a.num_dims-1;
    int32_t j = b.num_dims-1;
    int32_t k = c.num_dims-1;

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


Tensor add(const Tensor &a, const Tensor &b) {
    return op_tensor(a, b, "+");
}


Tensor subtract(const Tensor &a, const Tensor &b) {
    return op_tensor(a, b, "-");
}


Tensor mul(const Tensor &a, const Tensor &b) {
    return op_tensor(a, b, "*");
}


Tensor div(const Tensor &a, const Tensor &b) {
    return op_tensor(a, b, "/");
}


Tensor *prod(Tensor *a, Tensor *b, const uint32_t a_rows, const uint32_t a_cols, const uint32_t b_rows, const uint32_t b_cols) {
    assert(a_cols == b_rows && "Invalid shapes for input Tensor arrays, a_cols != b_rows.");
    Tensor *c = new Tensor[a_rows*b_cols];

    for (uint32_t i = 0; i < a_rows; i++) {
        for (uint32_t j = 0; j < b_cols; j++) {
            uint32_t idx = i*b_cols + j;
            for (uint32_t k = 0; k < a_cols; k++) {
                std::cout << a[i*a_cols + k].shape[0] << " " << a[i*a_cols + k].shape[1] << " " << b[k*b_cols + j].shape[0] << " " << b[k*b_cols + j].shape[1] << std::endl;
                if (k == 0) c[idx] = dotp(a[i*a_cols + k], b[k*b_cols + j]);
                else {
                    Tensor d = dotp(a[i*a_cols + k], b[k*b_cols + j]);
                    assert(is_same_shape(c[idx], d) && "Shapes for tensors do not match for summation of values.");
                    uint32_t n = get_total_shape(c[idx]);
                    for (uint32_t h = 0; h < n; h++) c[idx].values[h] += d.values[h];
                }
            }
        }
    }

    return c;
}


Tensor gemm(const Tensor &a, const Tensor &b, const Tensor &c, const float alpha, const float beta) {
    Tensor d = dotp(a, b);
    uint32_t n = get_total_shape(d);
    for (uint32_t i = 0; i < n; i++) d.values[i] *= alpha;

    Tensor e = {c.shape, c.values, c.num_dims, c.scalar};
    n = get_total_shape(e);
    for (uint32_t i = 0; i < n; i++) e.values[i] *= beta;

    return add(d, e);
}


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

    float *max_values = new float[m];

    omp_set_num_threads(8);
    #pragma omp parallel for shared(b, max_values)
    for (uint32_t i = 0; i < m; i++) {
        max_values[i] = -1.0e300;
        for (uint32_t j = 0; j < p; j++) max_values[i] = max(max_values[i], b.values[i*p + j]);
    }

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

    if (axis < a.num_dims-1) out = transpose(out, axis, out.num_dims-1);
    return out;
}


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

    return out;
}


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


float *get_random_normal(const uint32_t n) {
    float *out = new float[n];
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<double> dist(0.0, 1.0);

    for (uint32_t i = 0; i < n; i++) out[i] = dist(gen);

    return out;
}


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
