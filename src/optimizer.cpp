/**
 * optimizer.cpp - Adam optimiser operating on the graph's parameter nodes.
 */
#include "autograd.h"

/**
 * Construct an Adam optimiser for all currently registered parameters.
 *
 * Defaults: beta_1 = 0.9, beta_2 = 0.999, epsilon = 1e-8. Create it after all
 * ParameterNodes exist, since the moment buffers are sized from GraphContext::num_params.
 *
 * @param learning_rate step size alpha
 */
AdamOptim::AdamOptim(const float learning_rate) {
    this->num_params = GraphContext::num_params;
    this->alpha = learning_rate;
    this->beta_1 = 0.9;
    this->beta_2 = 0.999;
    this->epsilon = 1.0e-8;
    this->iter = 1;
    this->m = new Tensor[num_params];
    this->v = new Tensor[num_params];
}

/**
 * Free the first/second moment buffers.
 */
AdamOptim::~AdamOptim(){
    for (uint32_t i = 0; i < num_params; i++) {
        delete_tensor(m[i]);
        delete_tensor(v[i]);
    }

    delete[] m;
    delete[] v;
}

/**
 * Perform one Adam update step on every parameter.
 *
 * m <- b1*m + (1-b1)*g ;  v <- b2*v + (1-b2)*g^2
 * param -= alpha * (m/(1-b1^t)) / sqrt(v/(1-b2^t))
 *
 * @param gradients array of num_params gradient tensors, ordered by param_id
 * @param (each with the same shape as the matching parameter; not freed here)
 */
void AdamOptim::optimize(Tensor *gradients) {
    for (uint32_t i = 0; i < num_params; i++) {
        Node *param_node = GraphContext::param_node_list[i];
        Tensor *param_val = &param_node->node_val;
        Tensor grad = gradients[i];

        // First step: allocate zero-initialised moment estimates shaped like the gradient.
        if (iter == 1) {
            m[i] = copy_tensor(grad, true);
            v[i] = copy_tensor(grad, true);
        }

        // Update the biased first-moment estimate m.
        Tensor a_m = mul_constant(m[i], beta_1);
        Tensor b_m = mul_constant(grad, 1.0-beta_1);
        Tensor new_m = add(a_m, b_m);
        delete_tensor(m[i]);
        m[i] = new_m;

        // Update the biased second-moment estimate v (uses g*g).
        Tensor a_v = mul_constant(v[i], beta_2);
        Tensor c_v = mul(grad, grad);
        Tensor b_v = mul_constant(c_v, 1.0-beta_2);
        Tensor new_v = add(a_v, b_v);
        delete_tensor(v[i]);
        v[i] = new_v;

        // Bias-corrected moments, then the step y = alpha * m_hat / sqrt(v_hat).
        Tensor m_alt = mul_constant(m[i], 1.0/(1.0-pow(beta_1, iter)));
        Tensor v_alt = mul_constant(v[i], 1.0/(1.0-pow(beta_2, iter)));

        Tensor x = mul_constant(m_alt, alpha);
        Tensor z = power(v_alt, 0.5);
        Tensor y = div(x, z);

        // Apply the update in place to the parameter's current value.
        uint32_t n = get_total_shape(y);

        omp_set_num_threads(8);
        #pragma omp parallel for shared(y, param_val)
        for (uint32_t j = 0; j < n; j++) param_val[0].values[j] -= y.values[j];

        // Release all temporaries created for this parameter.
        delete_tensor(a_m);
        delete_tensor(b_m);
        delete_tensor(a_v);
        delete_tensor(b_v);
        delete_tensor(c_v);
        delete_tensor(m_alt);
        delete_tensor(v_alt);
        delete_tensor(x);
        delete_tensor(y);
        delete_tensor(z);
    }

    // Advance the timestep used for bias correction.
    iter++;
}
