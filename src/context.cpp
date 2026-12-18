/**
 * context.cpp - global (static) state shared by all graph nodes.
 *
 * GraphContext tracks the registered parameter nodes, the number of input/
 * output placeholders, the forward-value cache and the gradient table.
 */
#include "autograd.h"

// Definitions of the static members declared in autograd.h.
vector<Node*> GraphContext::param_node_list;
uint32_t GraphContext::num_params = 0;
uint32_t GraphContext::num_inputs = 0;
uint32_t GraphContext::num_outputs = 0;
unordered_map<Node*, Tensor> GraphContext::fwd_cache;
unordered_map<Node*, Tensor> GraphContext::gradients;

/**
 * Reset the whole graph state (call once before building a new graph).
 *
 * Frees cached tensors, forgets registered parameters and resets the input/output counters.
 * Node objects themselves are NOT deleted here.
 */
void GraphContext::init() {
    reset_cache();
    param_node_list = vector<Node*>{};
    num_params = 0;
    num_inputs = 0;
    num_outputs = 0;
    fwd_cache = unordered_map<Node*, Tensor>{};
    gradients = unordered_map<Node*, Tensor>{};
}

/**
 * Register a parameter node (called from the ParameterNode constructor).
 *
 * @param node parameter node to track; its position gives its param_id
 */
void GraphContext::add_param_node(Node *node) {
    num_params++;
    param_node_list.push_back(node);
}

/**
 * Count a newly created InputNode (gives the next input_id).
 */
void GraphContext::add_input_node() {
    num_inputs++;
}

/**
 * Count a newly created OutputNode (gives the next output_id).
 */
void GraphContext::add_output_node() {
    num_outputs++;
}

/**
 * Number of registered parameter nodes.
 *
 * @return param count
 */
uint32_t GraphContext::get_num_params() {
    return num_params;
}

/**
 * Number of registered input placeholders.
 *
 * @return input count
 */
uint32_t GraphContext::get_num_inputs() {
    return num_inputs;
}

/**
 * Number of registered output (target) placeholders.
 *
 * @return output count
 */
uint32_t GraphContext::get_num_outputs() {
    return num_outputs;
}

/**
 * Look up a parameter node by its id (creation order).
 *
 * @param param_id index in [0, num_params)
 * @return pointer to the parameter node
 */
Node* GraphContext::get_node_from_param_id(const uint32_t param_id) {
    return GraphContext::param_node_list[param_id];
}

/**
 * Free and clear the forward-value cache and gradient table.
 *
 * Call before every forward pass. Forward results of constant/param nodes alias memory
 * owned elsewhere (inputs, parameters) and are therefore not freed; gradients always are.
 */
void GraphContext::reset_cache() {
    for (const auto& pair : fwd_cache) {
        Tensor h = pair.second;
        if (!pair.first->is_constant && !pair.first->is_param) delete_tensor(h);
    }

    for (const auto& pair : gradients) {
        Tensor h = pair.second;
        delete_tensor(h);
    }

    fwd_cache.clear();
    gradients.clear();
}

/**
 * Delete every node that has a cached forward value and free the tensors held by the context.
 *
 * WARNING: deletes node objects, so only use with heap-allocated nodes (as created by the
 * Python bindings). Stack-allocated nodes (as in the C++ demos) must not be passed through here.
 * The cached nodes must not be used afterwards.
 */
void GraphContext::dealloc() {
    for (const auto& pair : fwd_cache) {
        delete pair.first;
        Tensor h = pair.second;
        if (!pair.first->is_constant && !pair.first->is_param) delete_tensor(h);
    }

    for (const auto& pair : gradients) {
        Tensor h = pair.second;
        if (!pair.first->is_constant && !pair.first->is_param) delete_tensor(h);
    }

    fwd_cache.clear();
    gradients.clear();
}
