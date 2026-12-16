#include "autograd.h"

class ParameterNode : public Node {
    public:
        ParameterNode() {
            GraphContext::add_param_node(this);
            this->param_id = GraphContext::get_param_node_id(this);
            this->is_param = true;
        };
        ~ParameterNode(){};

        Tensor forward(Tensor *inputs, const uint32_t num_params) override {
            assert(num_params == GraphContext::num_params && "Number of parameters do not match in the input arguments.");
            assert(param_id != -1 && "Parameter not initialized.");

            GraphContext::fwd_cache[this] = inputs[param_id];
            return GraphContext::fwd_cache[this];
        };

        void backward(const Tensor &vjp) override {
            if (GraphContext::gradients.find(this) == GraphContext::gradients.end()) GraphContext::gradients[this] = vjp;
            else GraphContext::gradients[this] = add(GraphContext::gradients[this], vjp);
        };
};


class ConstantNode : public Node {
    public:
        Tensor constant_value;

        ConstantNode(){this->is_constant=true;};
        ConstantNode(Tensor &constant_value) {
            this->constant_value = constant_value;
            this->is_constant=true;
        };
        ~ConstantNode(){};

        Tensor forward(Tensor *inputs, const uint32_t num_params) override {
            assert(num_params == GraphContext::num_params && "Number of parameters do not match in the input arguments.");

            GraphContext::fwd_cache[this] = constant_value;
            return GraphContext::fwd_cache[this];
        };

        void backward(const Tensor &vjp) override {
            if (GraphContext::gradients.find(this) == GraphContext::gradients.end()) GraphContext::gradients[this] = vjp;
            else GraphContext::gradients[this] = add(GraphContext::gradients[this], vjp);
        };
};


class SumNode : public Node {
    public:
        Node *u;
        Node *v;

        SumNode(Node &u, Node &v) {
            this->u = &u;
            this->v = &v;
        };
        ~SumNode(){};

        Tensor forward(Tensor *inputs, const uint32_t num_params) override {
            assert(num_params == GraphContext::num_params && "Number of parameters do not match in the input arguments.");

            if (GraphContext::fwd_cache.find(this) == GraphContext::fwd_cache.end()) {
                Tensor u_val = u->forward(inputs, num_params);
                Tensor v_val = v->forward(inputs, num_params);

                assert(u_val.shape[0] == v_val.shape[0] && "Batch dimensions must match in sum forward.");
                GraphContext::fwd_cache[this] = add(u_val, v_val);
            }

            return GraphContext::fwd_cache[this];
        };

        void backward(const Tensor &vjp) override {
            if (GraphContext::gradients.find(this) == GraphContext::gradients.end()) GraphContext::gradients[this] = vjp;
            else GraphContext::gradients[this] = add(GraphContext::gradients[this], vjp);

            Tensor *out = new Tensor[2];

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

            omp_set_num_threads(8);
            #pragma omp parallel for shared(out)
            for (uint32_t i = 0; i < n0; i++) out[0].values[i] = 0.0;

            Tensor u_new = expand_shape(u_val, w_val);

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

            omp_set_num_threads(8);
            #pragma omp parallel for shared(out)
            for (uint32_t i = 0; i < n1; i++) out[1].values[i] = 0.0;

            Tensor v_new = expand_shape(v_val, w_val);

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


class SubNode : public Node {
    public:
        Node *u;
        Node *v;

        SubNode(Node &u, Node &v) {
            this->u = &u;
            this->v = &v;
        };
        ~SubNode(){};

        Tensor forward(Tensor *inputs, const uint32_t num_params) override {
            assert(num_params == GraphContext::num_params && "Number of parameters do not match in the input arguments.");

            if (GraphContext::fwd_cache.find(this) == GraphContext::fwd_cache.end()) {
                Tensor u_val = u->forward(inputs, num_params);
                Tensor v_val = v->forward(inputs, num_params);
                GraphContext::fwd_cache[this] = subtract(u_val, v_val);
            }

            return GraphContext::fwd_cache[this];
        };

        void backward(const Tensor &vjp) override {
            if (GraphContext::gradients.find(this) == GraphContext::gradients.end()) GraphContext::gradients[this] = vjp;
            else GraphContext::gradients[this] = add(GraphContext::gradients[this], vjp);

            Tensor *out = new Tensor[2];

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


class MulNode : public Node {
    public:
        Node *u;
        Node *v;

        MulNode(Node &u, Node &v) {
            this->u = &u;
            this->v = &v;
        };
        ~MulNode(){};

        Tensor forward(Tensor *inputs, const uint32_t num_params) override {
            assert(num_params == GraphContext::num_params && "Number of parameters do not match in the input arguments.");

            if (GraphContext::fwd_cache.find(this) == GraphContext::fwd_cache.end()) {
                Tensor u_val = u->forward(inputs, num_params);
                Tensor v_val = v->forward(inputs, num_params);
                GraphContext::fwd_cache[this] = mul(u_val, v_val);
            }

            return GraphContext::fwd_cache[this];
        };

        void backward(const Tensor &vjp) override {
            if (GraphContext::gradients.find(this) == GraphContext::gradients.end()) GraphContext::gradients[this] = vjp;
            else GraphContext::gradients[this] = add(GraphContext::gradients[this], vjp);

            Tensor *out = new Tensor[2];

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


class DotpNode : public Node {
    public:
        Node *u;
        Node *v;

        DotpNode(Node &u, Node &v) {
            this->u = &u;
            this->v = &v;
        };
        ~DotpNode(){};

        Tensor forward(Tensor *inputs, const uint32_t num_params) override {
            assert(num_params == GraphContext::num_params && "Number of parameters do not match in the input arguments.");

            if (GraphContext::fwd_cache.find(this) == GraphContext::fwd_cache.end()) {
                Tensor u_val = u->forward(inputs, num_params);
                Tensor v_val = v->forward(inputs, num_params);
                GraphContext::fwd_cache[this] = dotp(u_val, v_val);
            }

            return GraphContext::fwd_cache[this];
        };

        void backward(const Tensor &vjp) override {
            if (GraphContext::gradients.find(this) == GraphContext::gradients.end()) GraphContext::gradients[this] = vjp;
            else GraphContext::gradients[this] = add(GraphContext::gradients[this], vjp);

            Tensor *out = new Tensor[2];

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

            omp_set_num_threads(8);
            #pragma omp parallel for shared(out)
            for (uint32_t i = 0; i < n0; i++) out[0].values[i] = 0.0;

            out[1].num_dims = 2;
            out[1].shape = new uint32_t[2];
            out[1].shape[0] = batch;
            out[1].shape[1] = p;

            uint32_t n1 = get_total_shape(out[1]);
            out[1].values = new float[n1];

            omp_set_num_threads(8);
            #pragma omp parallel for shared(out)
            for (uint32_t i = 0; i < n1; i++) out[1].values[i] = 0.0;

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


class TransposeNode : public Node {
    public:
        Node *u;
        uint32_t axis_a;
        uint32_t axis_b;

        TransposeNode(Node &u, const uint32_t axis_a, const uint32_t axis_b) {
            this->u = &u;
            this->axis_a = axis_a;
            this->axis_b = axis_b;
        };
        ~TransposeNode(){};

        Tensor forward(Tensor *inputs, const uint32_t num_params) override {
            assert(num_params == GraphContext::num_params && "Number of parameters do not match in the input arguments.");

            if (GraphContext::fwd_cache.find(this) == GraphContext::fwd_cache.end()) {
                Tensor u_val = u->forward(inputs, num_params);
                GraphContext::fwd_cache[this] = transpose(u_val, axis_a, axis_b);
            }

            return GraphContext::fwd_cache[this];
        };

        void backward(const Tensor &vjp) override {
            if (GraphContext::gradients.find(this) == GraphContext::gradients.end()) GraphContext::gradients[this] = vjp;
            else GraphContext::gradients[this] = add(GraphContext::gradients[this], vjp);

            Tensor *out = new Tensor[1];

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

            omp_set_num_threads(8);
            #pragma omp parallel for shared(out)
            for (uint32_t i = 0; i < n0; i++) out[0].values[i] = 0.0;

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


class SoftmaxNode : public Node {
    public:
        Node *u;
        uint32_t axis;

        SoftmaxNode(Node &u, const uint32_t axis) {
            this->u = &u;
            this->axis = axis;
        };
        ~SoftmaxNode(){};

        Tensor forward(Tensor *inputs, const uint32_t num_params) override {
            assert(num_params == GraphContext::num_params && "Number of parameters do not match in the input arguments.");

            if (GraphContext::fwd_cache.find(this) == GraphContext::fwd_cache.end()) {
                Tensor u_val = u->forward(inputs, num_params);
                GraphContext::fwd_cache[this] = softmax(u_val, axis);
            }

            return GraphContext::fwd_cache[this];
        };

        void backward(const Tensor &vjp) override {
            if (GraphContext::gradients.find(this) == GraphContext::gradients.end()) GraphContext::gradients[this] = vjp;
            else GraphContext::gradients[this] = add(GraphContext::gradients[this], vjp);

            Tensor *out = new Tensor[1];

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

            omp_set_num_threads(8);
            #pragma omp parallel for shared(out)
            for (uint32_t i = 0; i < n0; i++) out[0].values[i] = 0.0;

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


class LeakyReluNode : public Node {
    public:
        Node *u;
        float alpha;

        LeakyReluNode(Node &u, const float alpha) {
            this->u = &u;
            this->alpha = alpha;
        };
        ~LeakyReluNode(){};

        Tensor forward(Tensor *inputs, const uint32_t num_params) override {
            assert(num_params == GraphContext::num_params && "Number of parameters do not match in the input arguments.");

            if (GraphContext::fwd_cache.find(this) == GraphContext::fwd_cache.end()) {
                Tensor u_val = u->forward(inputs, num_params);
                GraphContext::fwd_cache[this] = leakyrelu(u_val, alpha);
            }

            return GraphContext::fwd_cache[this];
        };

        void backward(const Tensor &vjp) override {
            if (GraphContext::gradients.find(this) == GraphContext::gradients.end()) GraphContext::gradients[this] = vjp;
            else GraphContext::gradients[this] = add(GraphContext::gradients[this], vjp);

            Tensor *out = new Tensor[1];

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

            omp_set_num_threads(8);
            #pragma omp parallel for shared(out)
            for (uint32_t i = 0; i < n0; i++) out[0].values[i] = 0.0;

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

class MSENode : public Node {
    public:
        Node *u;
        Node *v;

        MSENode(Node &u, Node &v) {
            this->u = &u;
            this->v = &v;
        };
        ~MSENode(){};

        Tensor forward(Tensor *inputs, const uint32_t num_params) override {
            assert(num_params == GraphContext::num_params && "Number of parameters do not match in the input arguments.");

            if (GraphContext::fwd_cache.find(this) == GraphContext::fwd_cache.end()) {
                Tensor u_val = u->forward(inputs, num_params);
                Tensor v_val = v->forward(inputs, num_params);
                GraphContext::fwd_cache[this] = mse(u_val, v_val);
            }

            return GraphContext::fwd_cache[this];
        };

        void backward() override {
            Tensor *out = new Tensor[2];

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

            omp_set_num_threads(8);
            #pragma omp parallel for shared(out)
            for (uint32_t i = 0; i < n0; i++) {
                out[0].values[i] = 0.0;
                out[1].values[i] = 0.0;
            }

            omp_set_num_threads(8);
            #pragma omp parallel for shared(out, u_val, v_val)
            for (uint32_t i = 0; i < n0; i++) {
                out[0].values[i] = 2*(u_val.values[i]-v_val.values[i]);
                out[1].values[i] = 2*(v_val.values[i]-u_val.values[i]);
            }

            u->backward(out[0]);
            v->backward(out[1]);
        };
};


class CategoricalCrossEntropyNode : public Node {
    public:
        Node *u;
        Node *v;

        CategoricalCrossEntropyNode(Node &u, Node &v) {
            this->u = &u;
            this->v = &v;
        };
        ~CategoricalCrossEntropyNode(){};

        Tensor forward(Tensor *inputs, const uint32_t num_params) override {
            assert(num_params == GraphContext::num_params && "Number of parameters do not match in the input arguments.");

            if (GraphContext::fwd_cache.find(this) == GraphContext::fwd_cache.end()) {
                Tensor u_val = u->forward(inputs, num_params);
                Tensor v_val = v->forward(inputs, num_params);
                GraphContext::fwd_cache[this] = cat_cross_ent(u_val, v_val);
            }

            return GraphContext::fwd_cache[this];
        };

        void backward() override {
            Tensor *out = new Tensor[2];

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
                out[0].values[i] = -v_val.values[i]/(u_val.values[i] + 1.0e-8);
                out[1].values[i] = -log(u_val.values[i] + 1.0e-8);
            }

            u->backward(out[0]);
            v->backward(out[1]);
        };
};


class BinaryCrossEntropyNode : public Node {
    public:
        Node *u;
        Node *v;

        BinaryCrossEntropyNode(Node &u, Node &v) {
            this->u = &u;
            this->v = &v;
        };
        ~BinaryCrossEntropyNode(){};

        Tensor forward(Tensor *inputs, const uint32_t num_params) override {
            assert(num_params == GraphContext::num_params && "Number of parameters do not match in the input arguments.");

            if (GraphContext::fwd_cache.find(this) == GraphContext::fwd_cache.end()) {
                Tensor u_val = u->forward(inputs, num_params);
                Tensor v_val = v->forward(inputs, num_params);
                GraphContext::fwd_cache[this] = bin_cross_ent(u_val, v_val);
            }

            return GraphContext::fwd_cache[this];
        };

        void backward() override {
            Tensor *out = new Tensor[2];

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
                out[0].values[i] = -v_val.values[i]/(u_val.values[i] + 1.0e-8)+(1-v_val.values[i])/(1-u_val.values[i] + 1.0e-8);
                out[1].values[i] = -log(u_val.values[i] + 1.0e-8)+log(1-u_val.values[i] + 1.0e-8);
            }

            u->backward(out[0]);
            v->backward(out[1]);
        };
};


Tensor *backpropagate(Node &root) {
    root.backward();
    Tensor *out = new Tensor[GraphContext::num_params];
    for (uint32_t i = 0; i < GraphContext::num_params; i++) {
        Node *param_node = GraphContext::node_list[i];
        out[i] = GraphContext::gradients[param_node];
    }

    return out;
}


void test_network() {
    ParameterNode p0 = ParameterNode();
    ParameterNode p1 = ParameterNode();

    uint32_t batch_size = 4;

    Tensor *params = new Tensor[2];
    params[0].num_dims = 2;
    params[0].shape = new uint32_t[params[0].num_dims];
    params[0].shape[0] = 5;
    params[0].shape[1] = 3;
    uint32_t n0 = get_total_shape(params[0]);
    params[0].values = get_random_normal(n0);

    print_tensor(params[0]);

    params[1].num_dims = 2;
    params[1].shape = new uint32_t[params[1].num_dims];
    params[1].shape[0] = 5;
    params[1].shape[1] = 3;
    uint32_t n1 = get_total_shape(params[1]);
    params[1].values = get_random_normal(n1);

    print_tensor(params[1]);

    ConstantNode inp0 = ConstantNode();
    ConstantNode inp1 = ConstantNode();

    ConstantNode out = ConstantNode();

    Tensor inp_cnt0;
    inp_cnt0.num_dims = 3;
    inp_cnt0.shape = new uint32_t[inp_cnt0.num_dims];
    inp_cnt0.shape[0] = batch_size;
    inp_cnt0.shape[1] = 5;
    inp_cnt0.shape[2] = 3;
    uint32_t n2 = get_total_shape(inp_cnt0);
    inp_cnt0.values = get_random_normal(n2);
    inp0.constant_value = inp_cnt0;

    print_tensor(inp_cnt0);


    Tensor inp_cnt1;
    inp_cnt1.num_dims = 3;
    inp_cnt1.shape = new uint32_t[inp_cnt1.num_dims];
    inp_cnt1.shape[0] = batch_size;
    inp_cnt1.shape[1] = 5;
    inp_cnt1.shape[2] = 3;
    uint32_t n3 = get_total_shape(inp_cnt1);
    inp_cnt1.values = get_random_normal(n3);
    inp1.constant_value = inp_cnt1;

    print_tensor(inp_cnt1);


    Tensor out_cnt;
    out_cnt.num_dims = 3;
    out_cnt.shape = new uint32_t[out_cnt.num_dims];
    out_cnt.shape[0] = batch_size;
    out_cnt.shape[1] = 3;
    out_cnt.shape[2] = 3;
    uint32_t n4 = get_total_shape(out_cnt);
    out_cnt.values = get_random_normal(n4);
    out.constant_value = out_cnt;

    print_tensor(out_cnt);

    TransposeNode u0 = TransposeNode(inp0, 1, 2);
    TransposeNode u1 = TransposeNode(inp1, 1, 2);
    DotpNode u2 = DotpNode(u0, p0);
    DotpNode u3 = DotpNode(u1, p1);
    SumNode u4 = SumNode(u2, u3);
    LeakyReluNode u5 = LeakyReluNode(u4, 0.01);
    SoftmaxNode u6 = SoftmaxNode(u5, 2);
    MSENode u7 = MSENode(u6, out);

    std::cout << "Output" << std::endl;
    Tensor res = u7.forward(params, 2);
    print_tensor(res);

    Tensor *bwd = backpropagate(u7);
    print_tensor(bwd[0]);
    print_tensor(bwd[1]);

    Tensor *params_h = new Tensor[2];

    params_h[0].num_dims = 2;
    params_h[0].shape = new uint32_t[params_h[0].num_dims];
    params_h[0].shape[0] = 5;
    params_h[0].shape[1] = 3;
    uint32_t n5 = get_total_shape(params_h[0]);
    params_h[0].values = new float[n5];
    for (uint32_t i = 0; i < n5; i++) params_h[0].values[i] = params[0].values[i];


    params_h[1].num_dims = 2;
    params_h[1].shape = new uint32_t[params_h[1].num_dims];
    params_h[1].shape[0] = 5;
    params_h[1].shape[1] = 3;
    uint32_t n6 = get_total_shape(params_h[1]);
    params_h[1].values = new float[n6];
    for (uint32_t i = 0; i < n6; i++) params_h[1].values[i] = params[1].values[i];

    float h = 1.0e-3;

    for (uint32_t i = 0; i < n5; i++) {
        GraphContext::reset_cache();
        params_h[0].values[i] += h;
        Tensor res1 = u7.forward(params_h, 2);
        Tensor g = mul_constant(subtract(res1, res), 1.0/h);

        print_tensor(g);

        params_h[0].values[i] -= h;
    }

    std::cout << std::endl;

    for (uint32_t i = 0; i < n6; i++) {
        GraphContext::reset_cache();
        params_h[1].values[i] += h;
        Tensor res1 = u7.forward(params_h, 2);
        Tensor g = mul_constant(subtract(res1, res), 1.0/h);

        print_tensor(g);

        params_h[1].values[i] -= h;
    }

    std::cout << std::endl;
}


void test_train() {
    ParameterNode p0 = ParameterNode();
    ParameterNode p1 = ParameterNode();

    uint32_t batch_size = 32;

    Tensor *params = new Tensor[2];
    params[0].num_dims = 2;
    params[0].shape = new uint32_t[params[0].num_dims];
    params[0].shape[0] = 128;
    params[0].shape[1] = 64;
    uint32_t n0 = get_total_shape(params[0]);
    params[0].values = get_random_normal(n0);

    params[1].num_dims = 2;
    params[1].shape = new uint32_t[params[1].num_dims];
    params[1].shape[0] = 128;
    params[1].shape[1] = 64;
    uint32_t n1 = get_total_shape(params[1]);
    params[1].values = get_random_normal(n1);

    ConstantNode inp0 = ConstantNode();
    ConstantNode inp1 = ConstantNode();

    ConstantNode out = ConstantNode();

    Tensor inp_cnt0;
    inp_cnt0.num_dims = 3;
    inp_cnt0.shape = new uint32_t[inp_cnt0.num_dims];
    inp_cnt0.shape[0] = batch_size;
    inp_cnt0.shape[1] = 128;
    inp_cnt0.shape[2] = 32;
    uint32_t n2 = get_total_shape(inp_cnt0);
    inp_cnt0.values = get_random_normal(n2);
    inp0.constant_value = inp_cnt0;

    Tensor inp_cnt1;
    inp_cnt1.num_dims = 3;
    inp_cnt1.shape = new uint32_t[inp_cnt1.num_dims];
    inp_cnt1.shape[0] = batch_size;
    inp_cnt1.shape[1] = 128;
    inp_cnt1.shape[2] = 32;
    uint32_t n3 = get_total_shape(inp_cnt1);
    inp_cnt1.values = get_random_normal(n3);
    inp1.constant_value = inp_cnt1;

    Tensor out_cnt;
    out_cnt.num_dims = 3;
    out_cnt.shape = new uint32_t[out_cnt.num_dims];
    out_cnt.shape[0] = batch_size;
    out_cnt.shape[1] = 32;
    out_cnt.shape[2] = 64;
    uint32_t n4 = get_total_shape(out_cnt);
    out_cnt.values = get_random_normal(n4);
    out.constant_value = out_cnt;

    TransposeNode u0 = TransposeNode(inp0, 1, 2);
    TransposeNode u1 = TransposeNode(inp1, 1, 2);
    DotpNode u2 = DotpNode(u0, p0);
    DotpNode u3 = DotpNode(u1, p1);
    SumNode u4 = SumNode(u2, u3);
    LeakyReluNode u5 = LeakyReluNode(u4, 0.01);
    SoftmaxNode u6 = SoftmaxNode(u5, 2);
    MSENode u7 = MSENode(u6, out);

    AdamOptim optim = AdamOptim(GraphContext::num_params, 1.0e-3);

    for (uint32_t epoch = 0; epoch < 100; epoch++) {
        GraphContext::reset_cache();
        Tensor res = u7.forward(params, 2);
        Tensor g = axis_mean(res, 0);
        std::cout << "Loss at epoch=" + to_string(epoch) << " : " + to_string(g.values[0]) << std::endl;

        Tensor *bwd = backpropagate(u7);
        bwd[0] = axis_mean(bwd[0], 0);
        bwd[1] = axis_mean(bwd[1], 0);
        params = optim.optimize(params, bwd);
    }
}


int main(int argc, char* argv[]) {
    GraphContext::init();
    test_train();
    return 0;
}
