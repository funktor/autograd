/**
 * autograd.h - public interface of the C++ reverse-mode autograd library.
 *
 * Overview
 *  - Tensor:        minimal dense float32 tensor (raw pointers, manual ownership).
 *  - Node:          base class of a computation-graph node. forward() evaluates the
 *                   graph recursively (memoised in GraphContext::fwd_cache) and
 *                   backward() propagates vector-Jacobian products (vjp) to the inputs.
 *  - GraphContext:  global registry/cache (parameters, placeholders, forward cache, gradients).
 *  - AdamOptim:     Adam optimiser that updates the registered ParameterNodes.
 *  - free functions: tensor kernels implemented in tensor.cpp.
 *
 * The first dimension of every activation is the batch dimension.
 */
#ifndef AUTOGRAD_H
#define AUTOGRAD_H

#include <stdio.h>
#include <unistd.h>
#include <iostream>
#include <vector>
#include <algorithm>
#include <array>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <deque>
#include <tuple>
#include <map>
#include <fcntl.h>
#include <functional>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <cstring>
#include <string>
#include <random>
#include <algorithm>
#include <chrono>
#include <mutex>
#include <thread>
#include <ctime>
#include <stdbool.h>    // bool type
#include <fstream>
#include <cmath>
#include <variant>
#include <math.h>
#include <assert.h>
#include <queue>
#include <omp.h>
#include <cassert>

// Convenience for the whole project (vector, unordered_map, string, ...).
using namespace std;
/**
 * Dense row-major float32 tensor with manual memory management.
 *
 * The struct is a plain value type: copying it copies the pointers, NOT the data.
 * Whoever owns the buffers must release them exactly once with delete_tensor().
 */
struct Tensor {
    // Dimension sizes, array of `num_dims` entries (new[]-allocated).
    uint32_t *shape = nullptr;
    // Flat element storage, prod(shape) floats in row-major order (new[]-allocated).
    float *values = nullptr;
    // Rank of the tensor (0 for a scalar).
    uint32_t num_dims;
    // Value of a 0-d tensor (e.g. result of a 1-D . 1-D dot product); unused otherwise.
    float scalar;

    // A tensor is 'empty' (not yet materialised) while it has no shape.
    bool isEmpty() const {
        return shape == nullptr;
    }
};
/**
 * Base class of every graph node.
 *
 * Subclasses implement forward() (compute/caches the node's value from its
 * operands) and one of the backward() overloads:
 *  - backward(vjp): interior nodes receive the upstream gradient `vjp`,
 *  - backward():    loss nodes start the backward pass (their upstream gradient is 1).
 */
class Node {
    public:
        // True for ParameterNode: value is owned by the node and updated by the optimiser.
        bool is_param = false;
        // True for Input/Output/Constant nodes: their cached value aliases externally owned memory.
        bool is_constant = false;
        // Persistent value of a parameter node (unused by other node types).
        Tensor node_val;
        // Virtual so nodes can be deleted through a Node*.
        virtual ~Node(){};
        // Evaluate this node (recursively evaluating operands first) and return its value (cached in GraphContext::fwd_cache).
        virtual Tensor forward(Tensor *inputs, Tensor *outputs, const uint32_t num_inputs, const uint32_t num_outputs) {return Tensor();};
        // Accumulate the upstream gradient `vjp` and propagate it to the operands.
        virtual void backward(const Tensor &vjp) {};
        // Start backpropagation from a loss node.
        virtual void backward() {};
};

/**
 * Global (static) bookkeeping for the graph currently being built/run.
 * Call init() before creating the nodes of a new graph and reset_cache() before each forward pass.
 */
class GraphContext {
    public:
        // Parameter nodes in creation order (index == param_id).
        static vector<Node*> param_node_list;
        // Number of parameter nodes registered so far.
        static uint32_t num_params;
        // Number of InputNode placeholders created so far.
        static uint32_t num_inputs;
        // Number of OutputNode (target) placeholders created so far.
        static uint32_t num_outputs;
        // Memoised forward value of every node evaluated in the current pass.
        static unordered_map<Node*, Tensor> fwd_cache;
        // Gradient accumulated for every node during the current backward pass.
        static unordered_map<Node*, Tensor> gradients;

        // Reset all state (see context.cpp).
        static void init();
        // Register a ParameterNode; called from its constructor.
        static void add_param_node(Node *node);
        // Count a new InputNode.
        static void add_input_node();
        // Count a new OutputNode.
        static void add_output_node();
        // Accessors for the counters above.
        static uint32_t get_num_params();
        static uint32_t get_num_inputs();
        static uint32_t get_num_outputs();
        // Parameter node by id.
        static Node* get_node_from_param_id(const uint32_t param_id);
        // Free and clear fwd_cache/gradients (call before each forward pass).
        static void reset_cache();
        // Delete cached nodes and free context-owned tensors (see context.cpp for caveats).
        static void dealloc();
};


/**
 * Adam optimiser (Kingma & Ba, 2015) over all parameters registered in GraphContext.
 * Construct it after the graph is built; call optimize() once per step with the gradients.
 */
class AdamOptim {
    private:
        // Number of parameters being optimised.
        uint32_t num_params;
        // First-moment (mean) estimate per parameter.
        Tensor *m;
        // Second-moment (uncentred variance) estimate per parameter.
        Tensor *v;
        // Exponential decay rate of m.
        float beta_1;
        // Exponential decay rate of v.
        float beta_2;
        // Small constant for numerical stability.
        float epsilon;
        // Timestep t (starts at 1), used for bias correction.
        uint32_t iter;
        // Learning rate.
        float alpha;
    public:
        AdamOptim(const float learning_rate);
        ~AdamOptim();
        void optimize(Tensor *gradients);
};

// ---- Tensor helpers and kernels (implemented in tensor.cpp; see docs there) ----
uint32_t get_total_shape(const Tensor &a);
uint32_t get_total_shape(const Tensor &a, const uint32_t first_k_dims);
uint32_t *get_indices(const Tensor &a, const uint32_t idx);
uint32_t get_flat_index(const Tensor &a, uint32_t *indices);
uint32_t *adjust_indices(const Tensor &a, uint32_t *out_indices, const uint32_t out_dim);
bool is_same_shape(const Tensor &a, const Tensor &b);
float *get_random_normal(const uint32_t n);
void print_tensor(const Tensor &a);
Tensor expand_shape(const Tensor &a, const Tensor &c);
uint32_t get_flat_index(const Tensor &a, uint32_t *indices, const uint32_t exclude_axis);
Tensor copy_tensor(const Tensor &a, const bool init_zero);
Tensor create_tensor_from_values(const uint32_t *shape, const float *values, const uint32_t num_dims);
void delete_tensor(Tensor &tensor);

// ---- Math kernels (all return newly allocated tensors the caller must free with delete_tensor) ----
Tensor transpose(const Tensor &a, const uint32_t axis_a, const uint32_t axis_b);
Tensor op_tensor(const Tensor &a, const Tensor &b, const std::string op);
Tensor dotp(const Tensor &a, const Tensor &b);
Tensor add(const Tensor &a, const Tensor &b);
Tensor subtract(const Tensor &a, const Tensor &b);
Tensor mul(const Tensor &a, const Tensor &b);
Tensor div(const Tensor &a, const Tensor &b);
Tensor softmax(const Tensor &a, const uint32_t axis);
Tensor leakyrelu(const Tensor &a, const float alpha);
Tensor mse(const Tensor &pred, const Tensor &actual);
Tensor cat_cross_ent(const Tensor &pred, const Tensor &actual);
Tensor bin_cross_ent(const Tensor &pred, const Tensor &actual);
Tensor power(const Tensor &a, const float power);
Tensor mul_constant(const Tensor &a, const float constant);
Tensor batched_dotp(const Tensor &a, const Tensor &b);
Tensor axis_mean(const Tensor &a, const uint32_t axis);

#endif
