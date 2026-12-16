#include "autograd.h"

unordered_map<Node*, uint32_t> GraphContext::param_nodes;
vector<Node*> GraphContext::node_list;
uint32_t GraphContext::num_params = 0;
unordered_map<Node*, Tensor> GraphContext::fwd_cache;
unordered_map<Node*, Tensor> GraphContext::gradients;
bool is_batched;

void GraphContext::init() {
    param_nodes = unordered_map<Node*, uint32_t>{};
    node_list = vector<Node*>{};
    num_params = 0;
    fwd_cache = unordered_map<Node*, Tensor>{};
    gradients = unordered_map<Node*, Tensor>{};
}

void GraphContext::add_param_node(Node *node) {
    param_nodes[node] = num_params;
    num_params++;
    node_list.push_back(node);
}

uint32_t GraphContext::get_param_node_id(Node *node) {
    if (param_nodes.find(node) != param_nodes.end()) return param_nodes[node];
    return UINT32_MAX;
}

uint32_t GraphContext::get_num_params() {
    return num_params;
}

void GraphContext::reset_cache() {
    for (const auto& pair : fwd_cache) {
        Tensor h = pair.second;
        if (!pair.first->is_constant && !pair.first->is_param) {
            delete[] h.shape;
            delete[] h.values;
        }
    }

    fwd_cache.clear();
    gradients.clear();
}

void GraphContext::dealloc() {
    for (const auto& pair : fwd_cache) {
        delete pair.first;
        Tensor h = pair.second;
        delete[] h.shape;
        delete[] h.values;
    }

    for (const auto& pair : gradients) {
        Tensor h = pair.second;
        delete[] h.shape;
        delete[] h.values;
    }

    fwd_cache.clear();
    gradients.clear();
}
