/**
 * autograd.cpp - computation-graph node types and the backward driver.
 *
 * Each node class caches its forward value in GraphContext::fwd_cache and, on backward(),
 * (1) accumulates the incoming gradient into GraphContext::gradients and
 * (2) builds the vector-Jacobian product for each operand and forwards it.
 *
 * Gradient layout: every gradient is stored per-sample, flattened to shape (batch, features).
 * Parameter gradients therefore have a leading batch axis and must be averaged
 * (axis_mean(g, 0)) before being passed to AdamOptim::optimize().
 *
 * Ownership: tensors passed to a child's backward() end up owned by GraphContext::gradients
 * (released by reset_cache()).
 *
 * NOTE: this file is also textually included by pyautograd.pyx (cdef extern from "autograd.cpp"),
 * which is why setup.py must not compile it as a separate translation unit.
 */
#include "autograd.h"

/**
 * Trainable parameter (weights). Holds its own value in node_val, lazily initialised from N(0,1) on the first forward().
 * Registers itself in GraphContext and takes ownership of `shape` (delete[]d in the destructor).
 */
class ParameterNode : public Node {
    public:
        // Index of this parameter in GraphContext::param_node_list (matches the gradient order).
        uint32_t param_id;
        // Parameter dimensions (owned).
        uint32_t *shape;
        // Rank of the parameter.
        uint32_t num_dims;

        // shape must be new[]-allocated; ownership is transferred to the node.
        ParameterNode(uint32_t *shape, const uint32_t num_dims) {
            this->param_id = GraphContext::get_num_params();
            this->shape = shape;
            this->num_dims = num_dims;
            this->is_param = true;
            GraphContext::add_param_node(this);
        }
        // Frees the owned shape and the parameter values.
        ~ParameterNode(){
            delete[] shape;
            delete[] node_val.values;
        };

        // Cache and return this node's value (leaf node: nothing to evaluate recursively).
        Tensor forward(Tensor *inputs, Tensor *outputs, const uint32_t num_inputs, const uint32_t num_outputs) override {
            // First use: allocate the parameter and draw N(0,1) initial values.
            if (node_val.isEmpty()) {
                node_val.num_dims = num_dims;
                node_val.shape = shape;
                uint32_t n = get_total_shape(node_val);
                node_val.values = get_random_normal(n);
            }
            // Cache a shallow copy (aliases node_val; never freed by reset_cache because is_param).
            GraphContext::fwd_cache[this] = node_val;
            return GraphContext::fwd_cache[this];
        };

        void backward(const Tensor &vjp) override {
            // Accumulate the incoming gradient (a node used by several consumers receives several vjps).
            if (GraphContext::gradients.find(this) == GraphContext::gradients.end()) GraphContext::gradients[this] = vjp;
            else {
                Tensor grad = add(GraphContext::gradients[this], vjp);
                delete_tensor(GraphContext::gradients[this]);
                GraphContext::gradients[this] = grad;
            }
        };
};

/**
 * Placeholder for the input_id-th input tensor passed to forward(). Its value aliases caller memory (is_constant).
 */
class InputNode : public Node {
    public:
        // Position of this input in the `inputs` array given to forward().
        uint32_t input_id;

        // Takes the next free input id.
        InputNode() {
            this->input_id = GraphContext::get_num_inputs();
            GraphContext::add_input_node();
            this->is_constant=true;
        };
        ~InputNode(){};

        // Cache and return this node's value (leaf node: nothing to evaluate recursively).
        Tensor forward(Tensor *inputs, Tensor *outputs, const uint32_t num_inputs, const uint32_t num_outputs) override {
            // Fail fast if the caller passed fewer inputs than the graph declares.
            assert(input_id < num_inputs && "input_id >= num_inputs");
            GraphContext::fwd_cache[this] = inputs[input_id];
            return GraphContext::fwd_cache[this];
        };

        void backward(const Tensor &vjp) override {
            // Accumulate the incoming gradient (a node used by several consumers receives several vjps).
            if (GraphContext::gradients.find(this) == GraphContext::gradients.end()) GraphContext::gradients[this] = vjp;
            else {
                Tensor grad = add(GraphContext::gradients[this], vjp);
                delete_tensor(GraphContext::gradients[this]);
                GraphContext::gradients[this] = grad;
            }
        };
};


/**
 * Placeholder for the output_id-th target tensor passed to forward(). Its value aliases caller memory (is_constant).
 */
class OutputNode : public Node {
    public:
        // Position of this target in the `outputs` array given to forward().
        uint32_t output_id;

        // Takes the next free output id.
        OutputNode() {
            this->output_id = GraphContext::get_num_outputs();
            GraphContext::add_output_node();
            this->is_constant=true;
        };
        ~OutputNode(){};

        // Cache and return this node's value (leaf node: nothing to evaluate recursively).
        Tensor forward(Tensor *inputs, Tensor *outputs, const uint32_t num_inputs, const uint32_t num_outputs) override {
            // Fail fast if the caller passed fewer targets than the graph declares.
            assert(output_id < num_outputs && "output_id >= num_outputs");
            GraphContext::fwd_cache[this] = outputs[output_id];
            return GraphContext::fwd_cache[this];
        };

        void backward(const Tensor &vjp) override {
            // Accumulate the incoming gradient (a node used by several consumers receives several vjps).
            if (GraphContext::gradients.find(this) == GraphContext::gradients.end()) GraphContext::gradients[this] = vjp;
            else {
                Tensor grad = add(GraphContext::gradients[this], vjp);
                delete_tensor(GraphContext::gradients[this]);
                GraphContext::gradients[this] = grad;
            }
        };
};

/**
 * Wraps a fixed tensor. Owns the tensor and frees it in the destructor.
 */
class ConstantNode : public Node {
    public:
        // The wrapped value (owned).
        Tensor constant_value;

        // Takes ownership of the tensor's buffers.
        ConstantNode(Tensor &constant_value) {
            this->constant_value = constant_value;
            this->is_constant=true;
        };
        ~ConstantNode(){
            delete_tensor(constant_value);
        };

        // Cache and return this node's value (leaf node: nothing to evaluate recursively).
        Tensor forward(Tensor *inputs, Tensor *outputs, const uint32_t num_inputs, const uint32_t num_outputs) override {
            GraphContext::fwd_cache[this] = constant_value;
            return GraphContext::fwd_cache[this];
        };

        void backward(const Tensor &vjp) override {
            // Accumulate the incoming gradient (a node used by several consumers receives several vjps).
            if (GraphContext::gradients.find(this) == GraphContext::gradients.end()) GraphContext::gradients[this] = vjp;
            else {
                Tensor grad = add(GraphContext::gradients[this], vjp);
                delete_tensor(GraphContext::gradients[this]);
                GraphContext::gradients[this] = grad;
            }
        };
};


/**
 * w = u + v (element-wise, broadcasting). Batch dimensions of u and v must match.
 */
class SumNode : public Node {
    public:
        // Left operand (not owned).
        Node *u;
        // Right operand (not owned).
        Node *v;

        SumNode(Node &u, Node &v) {
            this->u = &u;
            this->v = &v;
        };
        ~SumNode(){};

        Tensor forward(Tensor *inputs, Tensor *outputs, const uint32_t num_inputs, const uint32_t num_outputs) override {
            // Memoised: evaluate the operands and compute this node only once per forward pass.
            if (GraphContext::fwd_cache.find(this) == GraphContext::fwd_cache.end()) {
                Tensor u_val = u->forward(inputs, outputs, num_inputs, num_outputs);
                Tensor v_val = v->forward(inputs, outputs, num_inputs, num_outputs);

                assert(u_val.shape[0] == v_val.shape[0] && "Batch dimensions must match in sum forward.");
                GraphContext::fwd_cache[this] = add(u_val, v_val);
            }

            return GraphContext::fwd_cache[this];
        };

        void backward(const Tensor &vjp) override {
            // Accumulate the incoming gradient (a node used by several consumers receives several vjps).
            if (GraphContext::gradients.find(this) == GraphContext::gradients.end()) GraphContext::gradients[this] = vjp;
            else {
                Tensor grad = add(GraphContext::gradients[this], vjp);
                delete_tensor(GraphContext::gradients[this]);
                GraphContext::gradients[this] = grad;
            }

            // d(u+v)/du = d(u+v)/dv = 1, so each operand gets the vjp scattered to its (possibly broadcast) position.
            // out[0]: gradient for u, out[1]: gradient for v; each shaped (batch, flattened operand size).
            Tensor *out = new Tensor[2];

            // Forward values saved during the forward pass (needed to compute the local Jacobians).
            Tensor u_val = GraphContext::fwd_cache[u];
            Tensor v_val = GraphContext::fwd_cache[v];
            Tensor w_val = GraphContext::fwd_cache[this];

            uint32_t n = get_total_shape(w_val);
            uint32_t m = get_total_shape(u_val);
            uint32_t p = get_total_shape(v_val);

            assert(vjp.num_dims == 2 && w_val.shape[0] == vjp.shape[0] && "Incorrect shape for vjp in sum backward.");

            uint32_t batch = w_val.shape[0];
            n /= batch;
            m /= batch;
            p /= batch;

            out[0].num_dims = 2;
            out[0].shape = new uint32_t[2];
            out[0].shape[0] = batch;
            out[0].shape[1] = m;

            uint32_t n0 = get_total_shape(out[0]);
            out[0].values = new float[n0];

            // Parallelise over the batch / elements.
            omp_set_num_threads(8);
            #pragma omp parallel for shared(out)
            for (uint32_t i = 0; i < n0; i++) out[0].values[i] = 0.0;

            Tensor u_new = expand_shape(u_val, w_val);

            // Parallelise over the batch / elements.
            omp_set_num_threads(8);
            #pragma omp parallel for shared(out, vjp, u_val, w_val, u_new)
            for (uint32_t i = 0; i < batch; i++) {
                for (uint32_t j = 0; j < n; j++) {
                    float z = vjp.values[i*n+j];
                    uint32_t *indices = get_indices(w_val, i*n+j);
                    uint32_t *u_indices = adjust_indices(u_val, indices, w_val.num_dims);
                    uint32_t u_index = get_flat_index(u_new, u_indices);
                    out[0].values[u_index] = z;

                    delete[] indices;
                    delete[] u_indices;
                }
            }

            delete[] u_new.shape;

            out[1].num_dims = 2;
            out[1].shape = new uint32_t[2];
            out[1].shape[0] = batch;
            out[1].shape[1] = p;

            uint32_t n1 = get_total_shape(out[1]);
            out[1].values = new float[n1];

            // Parallelise over the batch / elements.
            omp_set_num_threads(8);
            #pragma omp parallel for shared(out)
            for (uint32_t i = 0; i < n1; i++) out[1].values[i] = 0.0;

            Tensor v_new = expand_shape(v_val, w_val);

            // Parallelise over the batch / elements.
            omp_set_num_threads(8);
            #pragma omp parallel for shared(out, vjp, u_val, w_val, v_new)
            for (uint32_t i = 0; i < batch; i++) {
                for (uint32_t j = 0; j < n; j++) {
                    float z = vjp.values[i*n + j];
                    uint32_t *indices = get_indices(w_val, i*n+j);
                    uint32_t *v_indices = adjust_indices(v_val, indices, w_val.num_dims);
                    uint32_t v_index = get_flat_index(v_new, v_indices);
                    out[1].values[v_index] = z;

                    delete[] indices;
                    delete[] v_indices;
                }
            }

            delete[] v_new.shape;

            u->backward(out[0]);
            v->backward(out[1]);
        };
};


/**
 * w = u - v (element-wise, broadcasting).
 */
class SubNode : public Node {
    public:
        // Left operand (not owned).
        Node *u;
        // Right operand (not owned).
        Node *v;

        SubNode(Node &u, Node &v) {
            this->u = &u;
            this->v = &v;
        };
        ~SubNode(){};

        Tensor forward(Tensor *inputs, Tensor *outputs, const uint32_t num_inputs, const uint32_t num_outputs) override {
            // Memoised: evaluate the operands and compute this node only once per forward pass.
            if (GraphContext::fwd_cache.find(this) == GraphContext::fwd_cache.end()) {
                Tensor u_val = u->forward(inputs, outputs, num_inputs, num_outputs);
                Tensor v_val = v->forward(inputs, outputs, num_inputs, num_outputs);
                GraphContext::fwd_cache[this] = subtract(u_val, v_val);
            }

            return GraphContext::fwd_cache[this];
        };

        void backward(const Tensor &vjp) override {
            // Accumulate the incoming gradient (a node used by several consumers receives several vjps).
            if (GraphContext::gradients.find(this) == GraphContext::gradients.end()) GraphContext::gradients[this] = vjp;
            else {
                Tensor grad = add(GraphContext::gradients[this], vjp);
                delete_tensor(GraphContext::gradients[this]);
                GraphContext::gradients[this] = grad;
            }

            // d(u-v)/du = 1, d(u-v)/dv = -1. out[0]: gradient for u, out[1]: gradient for v.
            Tensor *out = new Tensor[2];

            // Forward values saved during the forward pass (needed to compute the local Jacobians).
            Tensor u_val = GraphContext::fwd_cache[u];
            Tensor v_val = GraphContext::fwd_cache[v];
            Tensor w_val = GraphContext::fwd_cache[this];

            uint32_t n = get_total_shape(w_val);
            uint32_t m = get_total_shape(u_val);
            uint32_t p = get_total_shape(v_val);

            assert(vjp.num_dims == 2 && w_val.shape[0] == vjp.shape[0] && "Incorrect shape for vjp in sub backward.");

            uint32_t batch = w_val.shape[0];
            n /= batch;
            m /= batch;
            p /= batch;

            out[0].num_dims = 2;
            out[0].shape = new uint32_t[2];
            out[0].shape[0] = batch;
            out[0].shape[1] = m;

            uint32_t n0 = get_total_shape(out[0]);
            out[0].values = new float[n0];
            for (uint32_t i = 0; i < n0; i++) out[0].values[i] = 0.0;

            Tensor u_new = expand_shape(u_val, w_val);

            for (uint32_t i = 0; i < batch; i++) {
                for (uint32_t j = 0; j < n; j++) {
                    float z = vjp.values[i*n+j];
                    uint32_t *indices = get_indices(w_val, i*n+j);
                    uint32_t *u_indices = adjust_indices(u_val, indices, w_val.num_dims);
                    uint32_t u_index = get_flat_index(u_new, u_indices);
                    out[0].values[u_index] = z;

                    delete[] indices;
                    delete[] u_indices;
                }
            }

            delete[] u_new.shape;

            out[1].num_dims = 2;
            out[1].shape = new uint32_t[2];
            out[1].shape[0] = batch;
            out[1].shape[1] = p;

            uint32_t n1 = get_total_shape(out[1]);
            out[1].values = new float[n1];
            for (uint32_t i = 0; i < n1; i++) out[1].values[i] = 0.0;

            Tensor v_new = expand_shape(v_val, w_val);

            for (uint32_t i = 0; i < batch; i++) {
                for (uint32_t j = 0; j < n; j++) {
                    float z = vjp.values[i*n + j];
                    uint32_t *indices = get_indices(w_val, i*n+j);
                    uint32_t *v_indices = adjust_indices(v_val, indices, w_val.num_dims);
                    uint32_t v_index = get_flat_index(v_new, v_indices);
                    out[1].values[v_index] = -z;

                    delete[] indices;
                    delete[] v_indices;
                }
            }

            delete[] v_new.shape;

            u->backward(out[0]);
            v->backward(out[1]);
        };
};


/**
 * w = u * v (element-wise product, broadcasting).
 */
class MulNode : public Node {
    public:
        // Left operand (not owned).
        Node *u;
        // Right operand (not owned).
        Node *v;

        MulNode(Node &u, Node &v) {
            this->u = &u;
            this->v = &v;
        };
        ~MulNode(){};

        Tensor forward(Tensor *inputs, Tensor *outputs, const uint32_t num_inputs, const uint32_t num_outputs) override {
            // Memoised: evaluate the operands and compute this node only once per forward pass.
            if (GraphContext::fwd_cache.find(this) == GraphContext::fwd_cache.end()) {
                Tensor u_val = u->forward(inputs, outputs, num_inputs, num_outputs);
                Tensor v_val = v->forward(inputs, outputs, num_inputs, num_outputs);
                GraphContext::fwd_cache[this] = mul(u_val, v_val);
            }

            return GraphContext::fwd_cache[this];
        };

        void backward(const Tensor &vjp) override {
            // Accumulate the incoming gradient (a node used by several consumers receives several vjps).
            if (GraphContext::gradients.find(this) == GraphContext::gradients.end()) GraphContext::gradients[this] = vjp;
            else {
                Tensor grad = add(GraphContext::gradients[this], vjp);
                delete_tensor(GraphContext::gradients[this]);
                GraphContext::gradients[this] = grad;
            }

            // d(u*v)/du = v, d(u*v)/dv = u. out[0]: gradient for u, out[1]: gradient for v.
            Tensor *out = new Tensor[2];

            // Forward values saved during the forward pass (needed to compute the local Jacobians).
            Tensor u_val = GraphContext::fwd_cache[u];
            Tensor v_val = GraphContext::fwd_cache[v];
            Tensor w_val = GraphContext::fwd_cache[this];

            uint32_t n = get_total_shape(w_val);
            uint32_t m = get_total_shape(u_val);
            uint32_t p = get_total_shape(v_val);

            assert(vjp.num_dims == 2 && w_val.shape[0] == vjp.shape[0] && "Incorrect shape for vjp in mul backward.");

            uint32_t batch = w_val.shape[0];
            n /= batch;
            m /= batch;
            p /= batch;

            out[0].num_dims = 2;
            out[0].shape = new uint32_t[2];
            out[0].shape[0] = batch;
            out[0].shape[1] = m;

            uint32_t n0 = get_total_shape(out[0]);
            out[0].values = new float[n0];
            for (uint32_t i = 0; i < n0; i++) out[0].values[i] = 0.0;

            out[1].num_dims = 2;
            out[1].shape = new uint32_t[2];
            out[1].shape[0] = batch;
            out[1].shape[1] = p;

            uint32_t n1 = get_total_shape(out[1]);
            out[1].values = new float[n1];
            for (uint32_t i = 0; i < n1; i++) out[1].values[i] = 0.0;

            Tensor u_new = expand_shape(u_val, w_val);
            Tensor v_new = expand_shape(v_val, w_val);

            for (uint32_t i = 0; i < batch; i++) {
                for (uint32_t j = 0; j < n; j++) {
                    float z = vjp.values[i*n+j];

                    uint32_t *indices = get_indices(w_val, i*n+j);
                    uint32_t *u_indices = adjust_indices(u_val, indices, w_val.num_dims);
                    uint32_t *v_indices = adjust_indices(v_val, indices, w_val.num_dims);
                    uint32_t u_index = get_flat_index(u_new, u_indices);
                    uint32_t v_index = get_flat_index(v_new, v_indices);

                    out[0].values[u_index] = z*v_val.values[v_index];
                    out[1].values[v_index] = z*u_val.values[u_index];

                    delete[] indices;
                    delete[] u_indices;
                    delete[] v_indices;
                }
            }

            delete[] u_new.shape;
            delete[] v_new.shape;

            u->backward(out[0]);
            v->backward(out[1]);
        };
};


/**
 * w = u . v (generalised matrix product). v must be a ParameterNode (backward() asserts this).
 * The gradient w.r.t. v is returned per-sample, shape (batch, size_of_v).
 */
class DotpNode : public Node {
    public:
        // Left operand (not owned).
        Node *u;
        // Right operand (not owned).
        Node *v;

        DotpNode(Node &u, Node &v) {
            this->u = &u;
            this->v = &v;
        };
        ~DotpNode(){};

        Tensor forward(Tensor *inputs, Tensor *outputs, const uint32_t num_inputs, const uint32_t num_outputs) override {
            // Memoised: evaluate the operands and compute this node only once per forward pass.
            if (GraphContext::fwd_cache.find(this) == GraphContext::fwd_cache.end()) {
                Tensor u_val = u->forward(inputs, outputs, num_inputs, num_outputs);
                Tensor v_val = v->forward(inputs, outputs, num_inputs, num_outputs);
                GraphContext::fwd_cache[this] = dotp(u_val, v_val);
            }

            return GraphContext::fwd_cache[this];
        };

        void backward(const Tensor &vjp) override {
            // Accumulate the incoming gradient (a node used by several consumers receives several vjps).
            if (GraphContext::gradients.find(this) == GraphContext::gradients.end()) GraphContext::gradients[this] = vjp;
            else {
                Tensor grad = add(GraphContext::gradients[this], vjp);
                delete_tensor(GraphContext::gradients[this]);
                GraphContext::gradients[this] = grad;
            }

            // For w = u . v: dL/du = vjp . v^T and dL/dv = u^T . vjp, computed per sample.
            // out[0]: gradient for u (batch, size_u); out[1]: per-sample gradient for the parameter v (batch, size_v).
            Tensor *out = new Tensor[2];

            // Forward values saved during the forward pass (needed to compute the local Jacobians).
            Tensor u_val = GraphContext::fwd_cache[u];
            Tensor v_val = GraphContext::fwd_cache[v];
            Tensor w_val = GraphContext::fwd_cache[this];

            uint32_t n = get_total_shape(w_val);
            uint32_t m = get_total_shape(u_val);
            uint32_t p = get_total_shape(v_val);

            assert(vjp.num_dims == 2 && w_val.shape[0] == vjp.shape[0] && "Incorrect shape for vjp in dotp backward.");
            assert(v->is_param && "v must be parameter node.");

            uint32_t batch = w_val.shape[0];
            n /= batch;
            m /= batch;

            out[0].num_dims = 2;
            out[0].shape = new uint32_t[2];
            out[0].shape[0] = batch;
            out[0].shape[1] = m;

            uint32_t n0 = get_total_shape(out[0]);
            out[0].values = new float[n0];

            // Parallelise over the batch / elements.
            omp_set_num_threads(8);
            #pragma omp parallel for shared(out)
            for (uint32_t i = 0; i < n0; i++) out[0].values[i] = 0.0;

            out[1].num_dims = 2;
            out[1].shape = new uint32_t[2];
            out[1].shape[0] = batch;
            out[1].shape[1] = p;

            uint32_t n1 = get_total_shape(out[1]);
            out[1].values = new float[n1];

            // Parallelise over the batch / elements.
            omp_set_num_threads(8);
            #pragma omp parallel for shared(out)
            for (uint32_t i = 0; i < n1; i++) out[1].values[i] = 0.0;

            // Parallelise over the batch / elements.
            omp_set_num_threads(8);
            #pragma omp parallel for shared(out, vjp, u_val, v_val, w_val)
            for (uint32_t i = 0; i < batch; i++) {
                for (uint32_t j = 0; j < n; j++) {
                    float z = vjp.values[i*n+j];
                    uint32_t *indices = get_indices(w_val, i*n+j);

                    uint32_t *u_indices = new uint32_t[u_val.num_dims];
                    uint32_t *v_indices = new uint32_t[v_val.num_dims];

                    for (uint32_t k = 0; k < u_val.num_dims-1; k++) u_indices[k] = indices[k];
                    for (uint32_t k = 0; k < v_val.num_dims-1; k++) v_indices[k] = indices[k+u_val.num_dims-1];
                    if (v_val.num_dims > 1) v_indices[v_val.num_dims-1] = v_indices[v_val.num_dims-2];

                    for (uint32_t k = 0; k < u_val.shape[u_val.num_dims-1]; k++) {
                        u_indices[u_val.num_dims-1] = k;

                        if (v_val.num_dims == 1) v_indices[v_val.num_dims-1] = k;
                        else v_indices[v_val.num_dims-2] = k;

                        uint32_t u_index = get_flat_index(u_val, u_indices);
                        uint32_t v_index = get_flat_index(v_val, v_indices);

                        out[0].values[u_index] += z*v_val.values[v_index];
                        out[1].values[i*p + v_index] += z*u_val.values[u_index];
                    }

                    delete[] indices;
                    delete[] u_indices;
                    delete[] v_indices;
                }
            }

            u->backward(out[0]);
            v->backward(out[1]);
        };
};


/**
 * w = swap axes (axis_a, axis_b) of u. The batch axis (0) must not be transposed.
 */
class TransposeNode : public Node {
    public:
        // Operand (not owned).
        Node *u;
        // First axis to swap.
        uint32_t axis_a;
        // Second axis to swap.
        uint32_t axis_b;

        TransposeNode(Node &u, const uint32_t axis_a, const uint32_t axis_b) {
            this->u = &u;
            this->axis_a = axis_a;
            this->axis_b = axis_b;
        };
        ~TransposeNode(){};

        Tensor forward(Tensor *inputs, Tensor *outputs, const uint32_t num_inputs, const uint32_t num_outputs) override {
            // Memoised: evaluate the operands and compute this node only once per forward pass.
            if (GraphContext::fwd_cache.find(this) == GraphContext::fwd_cache.end()) {
                Tensor u_val = u->forward(inputs, outputs, num_inputs, num_outputs);
                GraphContext::fwd_cache[this] = transpose(u_val, axis_a, axis_b);
            }

            return GraphContext::fwd_cache[this];
        };

        void backward(const Tensor &vjp) override {
            // Accumulate the incoming gradient (a node used by several consumers receives several vjps).
            if (GraphContext::gradients.find(this) == GraphContext::gradients.end()) GraphContext::gradients[this] = vjp;
            else {
                Tensor grad = add(GraphContext::gradients[this], vjp);
                delete_tensor(GraphContext::gradients[this]);
                GraphContext::gradients[this] = grad;
            }

            // The gradient of a transpose is the transpose of the gradient: swap the two axes back.
            Tensor *out = new Tensor[1];

            // Forward values saved during the forward pass (needed to compute the local Jacobians).
            Tensor u_val = GraphContext::fwd_cache[u];
            Tensor w_val = GraphContext::fwd_cache[this];

            uint32_t n = get_total_shape(w_val);
            uint32_t m = get_total_shape(u_val);

            assert(axis_a != 0 && axis_b != 0 && "Axis for softmax should not be batch dimension");
            assert(vjp.num_dims == 2 && vjp.shape[0] == w_val.shape[0] && "Incorrect shape for vjp in transpose backward.");
            assert(n == get_total_shape(vjp) && "Output and gradients do not match in transpose backward.");

            uint32_t batch = w_val.shape[0];
            n /= batch;
            m /= batch;

            out[0].num_dims = 2;
            out[0].shape = new uint32_t[2];
            out[0].shape[0] = batch;
            out[0].shape[1] = m;

            uint32_t n0 = get_total_shape(out[0]);
            out[0].values = new float[n0];

            // Parallelise over the batch / elements.
            omp_set_num_threads(8);
            #pragma omp parallel for shared(out)
            for (uint32_t i = 0; i < n0; i++) out[0].values[i] = 0.0;

            // Parallelise over the batch / elements.
            omp_set_num_threads(8);
            #pragma omp parallel for shared(out, vjp, u_val, w_val)
            for (uint32_t i = 0; i < batch; i++) {
                for (uint32_t j = 0; j < n; j++) {
                    float z = vjp.values[i*n+j];

                    uint32_t *indices = get_indices(w_val, i*n+j);
                    uint32_t h = indices[axis_a];
                    indices[axis_a] = indices[axis_b];
                    indices[axis_b] = h;
                    uint32_t u_index = get_flat_index(u_val, indices);
                    out[0].values[u_index] = z;

                    delete[] indices;
                }
            }

            u->backward(out[0]);
        };
};


/**
 * w = softmax(u) along `axis` (not the batch axis).
 */
class SoftmaxNode : public Node {
    public:
        // Operand (not owned).
        Node *u;
        // Axis along which the softmax normalises.
        uint32_t axis;

        SoftmaxNode(Node &u, const uint32_t axis) {
            this->u = &u;
            this->axis = axis;
        };
        ~SoftmaxNode(){};

        Tensor forward(Tensor *inputs, Tensor *outputs, const uint32_t num_inputs, const uint32_t num_outputs) override {
            // Memoised: evaluate the operands and compute this node only once per forward pass.
            if (GraphContext::fwd_cache.find(this) == GraphContext::fwd_cache.end()) {
                Tensor u_val = u->forward(inputs, outputs, num_inputs, num_outputs);
                GraphContext::fwd_cache[this] = softmax(u_val, axis);
            }

            return GraphContext::fwd_cache[this];
        };

        void backward(const Tensor &vjp) override {
            // Accumulate the incoming gradient (a node used by several consumers receives several vjps).
            if (GraphContext::gradients.find(this) == GraphContext::gradients.end()) GraphContext::gradients[this] = vjp;
            else {
                Tensor grad = add(GraphContext::gradients[this], vjp);
                delete_tensor(GraphContext::gradients[this]);
                GraphContext::gradients[this] = grad;
            }

            // Softmax Jacobian: dy_i/dx_j = y_i * (delta_ij - y_j). out[0] accumulates sum_i vjp_i * dy_i/dx_j.
            Tensor *out = new Tensor[1];

            // Forward values saved during the forward pass (needed to compute the local Jacobians).
            Tensor u_val = GraphContext::fwd_cache[u];
            Tensor w_val = GraphContext::fwd_cache[this];

            uint32_t n = get_total_shape(w_val);
            uint32_t m = get_total_shape(u_val);

            assert(axis != 0 && "Axis for softmax should not be batch dimension");
            assert(vjp.num_dims == 2 && vjp.shape[0] == w_val.shape[0] && "Incorrect shape for vjp in softmax backward.");
            assert(n == get_total_shape(vjp) && "Output and gradients do not match in transpose backward.");

            uint32_t batch = w_val.shape[0];
            n /= batch;
            m /= batch;

            out[0].num_dims = 2;
            out[0].shape = new uint32_t[2];
            out[0].shape[0] = batch;
            out[0].shape[1] = m;

            uint32_t n0 = get_total_shape(out[0]);
            out[0].values = new float[n0];

            // Parallelise over the batch / elements.
            omp_set_num_threads(8);
            #pragma omp parallel for shared(out)
            for (uint32_t i = 0; i < n0; i++) out[0].values[i] = 0.0;

            // Parallelise over the batch / elements.
            omp_set_num_threads(8);
            #pragma omp parallel for shared(out, vjp, u_val, w_val)
            for (uint32_t i = 0; i < batch; i++) {
                for (uint32_t j = 0; j < n; j++) {
                    float z = vjp.values[i*n+j];
                    uint32_t *indices = get_indices(w_val, i*n+j);
                    uint32_t *u_indices = new uint32_t[u_val.num_dims];

                    for (uint32_t k = 0; k < u_val.num_dims; k++) u_indices[k] = indices[k];

                    for (uint32_t k = 0; k < u_val.shape[axis]; k++) {
                        u_indices[axis] = k;
                        uint32_t u_index = get_flat_index(u_val, u_indices);
                        if (i*n+j == u_index) out[0].values[u_index] += z*w_val.values[i*n+j]*(1.0 - w_val.values[u_index]);
                        else out[0].values[u_index] += -z*w_val.values[i*n+j]*w_val.values[u_index];
                    }

                    delete[] indices;
                    delete[] u_indices;
                }
            }

            u->backward(out[0]);
        };
};


/**
 * w = leaky_relu(u, alpha) = u if u > 0 else alpha * u.
 */
class LeakyReluNode : public Node {
    public:
        // Operand (not owned).
        Node *u;
        // Slope applied to negative inputs.
        float alpha;

        LeakyReluNode(Node &u, const float alpha) {
            this->u = &u;
            this->alpha = alpha;
        };
        ~LeakyReluNode(){};

        Tensor forward(Tensor *inputs, Tensor *outputs, const uint32_t num_inputs, const uint32_t num_outputs) override {
            // Memoised: evaluate the operands and compute this node only once per forward pass.
            if (GraphContext::fwd_cache.find(this) == GraphContext::fwd_cache.end()) {
                Tensor u_val = u->forward(inputs, outputs, num_inputs, num_outputs);
                GraphContext::fwd_cache[this] = leakyrelu(u_val, alpha);
            }

            return GraphContext::fwd_cache[this];
        };

        void backward(const Tensor &vjp) override {
            // Accumulate the incoming gradient (a node used by several consumers receives several vjps).
            if (GraphContext::gradients.find(this) == GraphContext::gradients.end()) GraphContext::gradients[this] = vjp;
            else {
                Tensor grad = add(GraphContext::gradients[this], vjp);
                delete_tensor(GraphContext::gradients[this]);
                GraphContext::gradients[this] = grad;
            }

            // Derivative is 1 where the *input* was positive and alpha elsewhere.
            Tensor *out = new Tensor[1];

            // Forward values saved during the forward pass (needed to compute the local Jacobians).
            Tensor u_val = GraphContext::fwd_cache[u];
            Tensor w_val = GraphContext::fwd_cache[this];

            uint32_t n = get_total_shape(w_val);
            uint32_t m = get_total_shape(u_val);

            assert(vjp.num_dims == 2 && vjp.shape[0] == w_val.shape[0] && "Incorrect shape for vjp in transpose backward.");
            assert(n == get_total_shape(vjp) && "Output and gradients do not match in transpose backward.");

            uint32_t batch = w_val.shape[0];
            n /= batch;
            m /= batch;

            out[0].num_dims = 2;
            out[0].shape = new uint32_t[2];
            out[0].shape[0] = batch;
            out[0].shape[1] = m;

            uint32_t n0 = get_total_shape(out[0]);
            out[0].values = new float[n0];

            // Parallelise over the batch / elements.
            omp_set_num_threads(8);
            #pragma omp parallel for shared(out)
            for (uint32_t i = 0; i < n0; i++) out[0].values[i] = 0.0;

            // Parallelise over the batch / elements.
            omp_set_num_threads(8);
            #pragma omp parallel for shared(out, vjp, u_val)
            for (uint32_t i = 0; i < batch; i++) {
                for (uint32_t j = 0; j < n; j++) {
                    float z = vjp.values[i*n+j];
                    out[0].values[i*n+j] = z*((u_val.values[i*n+j] > 0)?1.0:alpha);
                }
            }

            u->backward(out[0]);
        };
};

/**
 * Loss: per-sample squared error between prediction u and target v, shape (batch, 1). Root of the graph: use backward() with no argument.
 */
class MSENode : public Node {
    public:
        // Left operand (not owned).
        Node *u;
        // Right operand (not owned).
        Node *v;

        MSENode(Node &u, Node &v) {
            this->u = &u;
            this->v = &v;
        };
        ~MSENode(){};

        Tensor forward(Tensor *inputs, Tensor *outputs, const uint32_t num_inputs, const uint32_t num_outputs) override {
            // Memoised: evaluate the operands and compute this node only once per forward pass.
            if (GraphContext::fwd_cache.find(this) == GraphContext::fwd_cache.end()) {
                Tensor u_val = u->forward(inputs, outputs, num_inputs, num_outputs);
                Tensor v_val = v->forward(inputs, outputs, num_inputs, num_outputs);
                GraphContext::fwd_cache[this] = mse(u_val, v_val);
            }

            return GraphContext::fwd_cache[this];
        };

        void backward() override {
            // Loss node = root of the graph: the upstream gradient is 1.
            // out[0]: dL/dpred (gradient for u), out[1]: dL/dtarget (gradient for v).
            Tensor *out = new Tensor[2];

            // Forward values saved during the forward pass (needed to compute the local Jacobians).
            Tensor u_val = GraphContext::fwd_cache[u];
            Tensor v_val = GraphContext::fwd_cache[v];
            Tensor w_val = GraphContext::fwd_cache[this];

            uint32_t m = get_total_shape(u_val);
            uint32_t batch = w_val.shape[0];
            m /= batch;

            out[0].num_dims = 2;
            out[0].shape = new uint32_t[2];
            out[0].shape[0] = batch;
            out[0].shape[1] = m;

            out[1].num_dims = 2;
            out[1].shape = new uint32_t[2];
            out[1].shape[0] = batch;
            out[1].shape[1] = m;

            uint32_t n0 = get_total_shape(out[0]);

            out[0].values = new float[n0];
            out[1].values = new float[n0];

            // Parallelise over the batch / elements.
            omp_set_num_threads(8);
            #pragma omp parallel for shared(out)
            for (uint32_t i = 0; i < n0; i++) {
                out[0].values[i] = 0.0;
                out[1].values[i] = 0.0;
            }

            // Parallelise over the batch / elements.
            omp_set_num_threads(8);
            #pragma omp parallel for shared(out, u_val, v_val)
            for (uint32_t i = 0; i < n0; i++) {
                // d/du (u-v)^2 = 2(u-v); d/dv = -2(u-v).
                out[0].values[i] = 2*(u_val.values[i]-v_val.values[i]);
                out[1].values[i] = 2*(v_val.values[i]-u_val.values[i]);
            }

            u->backward(out[0]);
            v->backward(out[1]);
        };
};


/**
 * Loss: per-sample categorical cross-entropy between probabilities u and one-hot targets v, shape (batch, 1). Use backward() with no argument.
 */
class CategoricalCrossEntropyNode : public Node {
    public:
        // Left operand (not owned).
        Node *u;
        // Right operand (not owned).
        Node *v;

        CategoricalCrossEntropyNode(Node &u, Node &v) {
            this->u = &u;
            this->v = &v;
        };
        ~CategoricalCrossEntropyNode(){};

        Tensor forward(Tensor *inputs, Tensor *outputs, const uint32_t num_inputs, const uint32_t num_outputs) override {
            // Memoised: evaluate the operands and compute this node only once per forward pass.
            if (GraphContext::fwd_cache.find(this) == GraphContext::fwd_cache.end()) {
                Tensor u_val = u->forward(inputs, outputs, num_inputs, num_outputs);
                Tensor v_val = v->forward(inputs, outputs, num_inputs, num_outputs);
                GraphContext::fwd_cache[this] = cat_cross_ent(u_val, v_val);
            }

            return GraphContext::fwd_cache[this];
        };

        void backward() override {
            // Loss node = root of the graph: the upstream gradient is 1.
            // out[0]: dL/dpred (gradient for u), out[1]: dL/dtarget (gradient for v).
            Tensor *out = new Tensor[2];

            // Forward values saved during the forward pass (needed to compute the local Jacobians).
            Tensor u_val = GraphContext::fwd_cache[u];
            Tensor v_val = GraphContext::fwd_cache[v];
            Tensor w_val = GraphContext::fwd_cache[this];

            uint32_t m = get_total_shape(u_val);
            uint32_t batch = w_val.shape[0];
            m /= batch;

            out[0].num_dims = 2;
            out[0].shape = new uint32_t[2];
            out[0].shape[0] = batch;
            out[0].shape[1] = m;

            out[1].num_dims = 2;
            out[1].shape = new uint32_t[2];
            out[1].shape[0] = batch;
            out[1].shape[1] = m;

            uint32_t n0 = get_total_shape(out[0]);

            out[0].values = new float[n0];
            out[1].values = new float[n0];

            for (uint32_t i = 0; i < n0; i++) {
                out[0].values[i] = 0.0;
                out[1].values[i] = 0.0;
            }

            for (uint32_t i = 0; i < n0; i++) {
                // d/du [-v log u] = -v/u ; d/dv = -log u (epsilon avoids division by / log of zero).
                out[0].values[i] = -v_val.values[i]/(u_val.values[i] + 1.0e-8);
                out[1].values[i] = -log(u_val.values[i] + 1.0e-8);
            }

            u->backward(out[0]);
            v->backward(out[1]);
        };
};


/**
 * Loss: per-sample binary cross-entropy between probabilities u and 0/1 targets v, shape (batch, 1). Use backward() with no argument.
 */
class BinaryCrossEntropyNode : public Node {
    public:
        // Left operand (not owned).
        Node *u;
        // Right operand (not owned).
        Node *v;

        BinaryCrossEntropyNode(Node &u, Node &v) {
            this->u = &u;
            this->v = &v;
        };
        ~BinaryCrossEntropyNode(){};

        Tensor forward(Tensor *inputs, Tensor *outputs, const uint32_t num_inputs, const uint32_t num_outputs) override {
            // Memoised: evaluate the operands and compute this node only once per forward pass.
            if (GraphContext::fwd_cache.find(this) == GraphContext::fwd_cache.end()) {
                Tensor u_val = u->forward(inputs, outputs, num_inputs, num_outputs);
                Tensor v_val = v->forward(inputs, outputs, num_inputs, num_outputs);
                GraphContext::fwd_cache[this] = bin_cross_ent(u_val, v_val);
            }

            return GraphContext::fwd_cache[this];
        };

        void backward() override {
            // Loss node = root of the graph: the upstream gradient is 1.
            // out[0]: dL/dpred (gradient for u), out[1]: dL/dtarget (gradient for v).
            Tensor *out = new Tensor[2];

            // Forward values saved during the forward pass (needed to compute the local Jacobians).
            Tensor u_val = GraphContext::fwd_cache[u];
            Tensor v_val = GraphContext::fwd_cache[v];
            Tensor w_val = GraphContext::fwd_cache[this];

            uint32_t m = get_total_shape(u_val);
            uint32_t batch = w_val.shape[0];
            m /= batch;

            out[0].num_dims = 2;
            out[0].shape = new uint32_t[2];
            out[0].shape[0] = batch;
            out[0].shape[1] = m;

            out[1].num_dims = 2;
            out[1].shape = new uint32_t[2];
            out[1].shape[0] = batch;
            out[1].shape[1] = m;

            uint32_t n0 = get_total_shape(out[0]);

            out[0].values = new float[n0];
            out[1].values = new float[n0];

            for (uint32_t i = 0; i < n0; i++) {
                out[0].values[i] = 0.0;
                out[1].values[i] = 0.0;
            }

            for (uint32_t i = 0; i < n0; i++) {
                // d/du of the BCE term; d/dv = -log(u) + log(1-u) (epsilon for stability).
                out[0].values[i] = -v_val.values[i]/(u_val.values[i] + 1.0e-8)+(1-v_val.values[i])/(1-u_val.values[i] + 1.0e-8);
                out[1].values[i] = -log(u_val.values[i] + 1.0e-8)+log(1-u_val.values[i] + 1.0e-8);
            }

            u->backward(out[0]);
            v->backward(out[1]);
        };
};


/**
 * Run the backward pass from a loss node and collect the parameter gradients.
 *
 * The returned tensors are shallow copies that alias GraphContext::gradients:
 * do not delete_tensor() them (reset_cache() does); only delete[] the array itself.
 * Each gradient has a leading batch axis; average it with axis_mean(g, 0) before optimising.
 *
 * @param root loss node (must support backward() with no argument), after a forward() pass
 * @return new[]-allocated array of GraphContext::num_params tensors, ordered by param_id
 */
Tensor *backpropagate(Node &root) {
    root.backward();
    Tensor *out = new Tensor[GraphContext::num_params];
    for (uint32_t i = 0; i < GraphContext::num_params; i++) {
        Node *param_node = GraphContext::param_node_list[i];
        out[i] = GraphContext::gradients[param_node];
    }

    return out;
}


/**
 * Manual demo / gradient check: builds a small two-branch network, prints the analytic gradients
 *
 * (backpropagate) and then finite-difference estimates (forward with param+h minus forward, / h)
 * for each element of both parameters so they can be compared by eye.
 */
void test_network() {
    uint32_t batch_size = 4;

    uint32_t num_dims_0 = 2;
    uint32_t num_dims_1 = 2;

    uint32_t *shape_0 = new uint32_t[num_dims_0];
    uint32_t *shape_1 = new uint32_t[num_dims_1];

    shape_0[0] = 5;
    shape_0[1] = 3;

    shape_1[0] = 5;
    shape_1[1] = 3;

    ParameterNode p0 = ParameterNode(shape_0, num_dims_0);
    ParameterNode p1 = ParameterNode(shape_1, num_dims_1);

    InputNode inp0 = InputNode();
    InputNode inp1 = InputNode();

    OutputNode out = OutputNode();

    Tensor inp_cnt0;
    inp_cnt0.num_dims = 3;
    inp_cnt0.shape = new uint32_t[inp_cnt0.num_dims];
    inp_cnt0.shape[0] = batch_size;
    inp_cnt0.shape[1] = 5;
    inp_cnt0.shape[2] = 3;
    uint32_t n2 = get_total_shape(inp_cnt0);
    inp_cnt0.values = get_random_normal(n2);

    print_tensor(inp_cnt0);


    Tensor inp_cnt1;
    inp_cnt1.num_dims = 3;
    inp_cnt1.shape = new uint32_t[inp_cnt1.num_dims];
    inp_cnt1.shape[0] = batch_size;
    inp_cnt1.shape[1] = 5;
    inp_cnt1.shape[2] = 3;
    uint32_t n3 = get_total_shape(inp_cnt1);
    inp_cnt1.values = get_random_normal(n3);

    print_tensor(inp_cnt1);


    Tensor out_cnt;
    out_cnt.num_dims = 3;
    out_cnt.shape = new uint32_t[out_cnt.num_dims];
    out_cnt.shape[0] = batch_size;
    out_cnt.shape[1] = 3;
    out_cnt.shape[2] = 3;
    uint32_t n4 = get_total_shape(out_cnt);
    out_cnt.values = get_random_normal(n4);

    print_tensor(out_cnt);

    // Build the graph: transpose each input, project with parameters, add, activate, normalise, score.
    TransposeNode u0 = TransposeNode(inp0, 1, 2);
    TransposeNode u1 = TransposeNode(inp1, 1, 2);
    DotpNode u2 = DotpNode(u0, p0);
    DotpNode u3 = DotpNode(u1, p1);
    SumNode u4 = SumNode(u2, u3);
    LeakyReluNode u5 = LeakyReluNode(u4, 0.01);
    SoftmaxNode u6 = SoftmaxNode(u5, 2);
    MSENode u7 = MSENode(u6, out);

    // Package inputs/targets in the arrays forward() expects.
    Tensor *inputs = new Tensor[2];
    Tensor *outputs = new Tensor[1];

    inputs[0] = inp_cnt0;
    inputs[1] = inp_cnt1;
    outputs[0] = out_cnt;

    std::cout << "Output" << std::endl;
    // Deep copy: reset_cache() below frees the cached forward output.
    Tensor res = copy_tensor(u7.forward(inputs, outputs, 2, 1), false);
    print_tensor(res);

    Tensor *bwd = backpropagate(u7);
    print_tensor(bwd[0]);
    print_tensor(bwd[1]);

    float h = 1.0e-3;

    for (uint32_t i = 0; i < get_total_shape(p0.node_val); i++) {
        GraphContext::reset_cache();
        p0.node_val.values[i] += h;
        Tensor res1 = u7.forward(inputs, outputs, 2, 1);
        Tensor g = mul_constant(subtract(res1, res), 1.0/h);

        print_tensor(g);

        p0.node_val.values[i] -= h;
    }

    std::cout << std::endl;

    for (uint32_t i = 0; i < get_total_shape(p1.node_val); i++) {
        GraphContext::reset_cache();
        p1.node_val.values[i] += h;
        Tensor res1 = u7.forward(inputs, outputs, 2, 1);
        Tensor g = mul_constant(subtract(res1, res), 1.0/h);

        print_tensor(g);

        p1.node_val.values[i] -= h;
    }

    std::cout << std::endl;
}


/**
 * Manual demo: trains the same network with Adam for 100 epochs on random data and prints the loss each epoch.
 */
void test_train() {
    uint32_t batch_size = 32;

    uint32_t num_dims_0 = 2;
    uint32_t num_dims_1 = 2;

    uint32_t *shape_0 = new uint32_t[num_dims_0];
    uint32_t *shape_1 = new uint32_t[num_dims_1];

    shape_0[0] = 128;
    shape_0[1] = 64;

    shape_1[0] = 128;
    shape_1[1] = 64;

    ParameterNode p0 = ParameterNode(shape_0, num_dims_0);
    ParameterNode p1 = ParameterNode(shape_1, num_dims_1);

    InputNode inp0 = InputNode();
    InputNode inp1 = InputNode();

    OutputNode out = OutputNode();

    Tensor inp_cnt0;
    inp_cnt0.num_dims = 3;
    inp_cnt0.shape = new uint32_t[inp_cnt0.num_dims];
    inp_cnt0.shape[0] = batch_size;
    inp_cnt0.shape[1] = 128;
    inp_cnt0.shape[2] = 32;
    uint32_t n2 = get_total_shape(inp_cnt0);
    inp_cnt0.values = get_random_normal(n2);

    Tensor inp_cnt1;
    inp_cnt1.num_dims = 3;
    inp_cnt1.shape = new uint32_t[inp_cnt1.num_dims];
    inp_cnt1.shape[0] = batch_size;
    inp_cnt1.shape[1] = 128;
    inp_cnt1.shape[2] = 32;
    uint32_t n3 = get_total_shape(inp_cnt1);
    inp_cnt1.values = get_random_normal(n3);

    Tensor out_cnt;
    out_cnt.num_dims = 3;
    out_cnt.shape = new uint32_t[out_cnt.num_dims];
    out_cnt.shape[0] = batch_size;
    out_cnt.shape[1] = 32;
    out_cnt.shape[2] = 64;
    uint32_t n4 = get_total_shape(out_cnt);
    out_cnt.values = get_random_normal(n4);

    // Build the graph: transpose each input, project with parameters, add, activate, normalise, score.
    TransposeNode u0 = TransposeNode(inp0, 1, 2);
    TransposeNode u1 = TransposeNode(inp1, 1, 2);
    DotpNode u2 = DotpNode(u0, p0);
    DotpNode u3 = DotpNode(u1, p1);
    SumNode u4 = SumNode(u2, u3);
    LeakyReluNode u5 = LeakyReluNode(u4, 0.01);
    SoftmaxNode u6 = SoftmaxNode(u5, 2);
    MSENode u7 = MSENode(u6, out);

    // Package inputs/targets in the arrays forward() expects.
    Tensor *inputs = new Tensor[2];
    Tensor *outputs = new Tensor[1];

    inputs[0] = inp_cnt0;
    inputs[1] = inp_cnt1;
    outputs[0] = out_cnt;

    AdamOptim optim = AdamOptim(1.0e-3);

    // Training loop: forward -> loss -> backward -> average over batch -> Adam step.
    for (uint32_t epoch = 0; epoch < 100; epoch++) {
        GraphContext::reset_cache();
        Tensor res = u7.forward(inputs, outputs, 2, 1);
        Tensor g = axis_mean(res, 0);
        std::cout << "Loss at epoch=" + to_string(epoch) << " : " + to_string(g.values[0]) << std::endl;

        Tensor *bwd = backpropagate(u7);
        bwd[0] = axis_mean(bwd[0], 0);
        bwd[1] = axis_mean(bwd[1], 0);

        optim.optimize(bwd);

        delete_tensor(bwd[0]);
        delete_tensor(bwd[1]);
    }
}


/**
 * Entry point of the standalone C++ binary: initialises the context and runs test_train().
 */
int main(int argc, char* argv[]) {
    GraphContext::init();
    test_train();
    return 0;
}
