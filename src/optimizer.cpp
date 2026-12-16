#include "autograd.h"

AdamOptim::AdamOptim(const uint32_t num_params, const float learning_rate) {
    this->num_params = num_params;
    this->alpha = learning_rate;
    this->beta_1 = 0.9;
    this->beta_2 = 0.999;
    this->epsilon = 1.0e-8;
    this->iter = 1;
    this->m = new Tensor[num_params];
    this->v = new Tensor[num_params];
}

AdamOptim::~AdamOptim(){
    for (uint32_t i = 0; i < num_params; i++) {
        delete[] m[i].shape;
        delete[] m[i].values;

        delete[] v[i].shape;
        delete[] v[i].values;
    }

    delete[] m;
    delete[] v;
}

Tensor *AdamOptim::optimize(Tensor *curr_values, Tensor *gradients) {
    for (uint32_t i = 0; i < num_params; i++) {
        Tensor grad = gradients[i];

        if (iter == 1) {
            m[i] = copy_tensor(grad, true);
            v[i] = copy_tensor(grad, true);
        }

        Tensor a_m = mul_constant(m[i], beta_1);
        Tensor b_m = mul_constant(grad, 1.0-beta_1);
        Tensor new_m = add(a_m, b_m);
        delete[] m[i].shape;
        delete[] m[i].values;
        m[i] = new_m;

        Tensor a_v = mul_constant(v[i], beta_2);
        Tensor c_v = mul(grad, grad);
        Tensor b_v = mul_constant(c_v, 1.0-beta_2);
        Tensor new_v = add(a_v, b_v);
        delete[] v[i].shape;
        delete[] v[i].values;
        v[i] = new_v;

        Tensor m_alt = mul_constant(m[i], 1.0/(1.0-pow(beta_1, iter)));
        Tensor v_alt = mul_constant(v[i], 1.0/(1.0-pow(beta_2, iter)));

        Tensor x = mul_constant(m_alt, alpha);
        Tensor z = power(v_alt, 0.5);
        Tensor y = div(x, z);

        uint32_t n = get_total_shape(y);

        omp_set_num_threads(8);
        #pragma omp parallel for shared(y, curr_values)
        for (uint32_t j = 0; j < n; j++) curr_values[i].values[j] -= y.values[j];

        delete[] a_m.shape;
        delete[] a_m.values;

        delete[] b_m.shape;
        delete[] b_m.values;

        delete[] a_v.shape;
        delete[] a_v.values;

        delete[] b_v.shape;
        delete[] b_v.values;

        delete[] c_v.shape;
        delete[] c_v.values;

        delete[] m_alt.shape;
        delete[] m_alt.values;

        delete[] v_alt.shape;
        delete[] v_alt.values;

        delete[] x.shape;
        delete[] x.values;

        delete[] y.shape;
        delete[] y.values;

        delete[] z.shape;
        delete[] z.values;
    }

    iter++;
    return curr_values;
}
