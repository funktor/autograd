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

using namespace std;

struct Tensor {
    uint32_t *shape;
    float *values;
    uint32_t num_dims;
    float scalar;
};

class Node {
    public:
        int32_t param_id = -1;
        bool is_param = false;
        bool is_constant = false;
        virtual ~Node(){};
        virtual Tensor forward(Tensor *inputs, const uint32_t num_params) {return Tensor();};
        virtual void backward(const Tensor &vjp) {};
        virtual void backward() {};
};

class GraphContext {
    public:
        static unordered_map<Node*, uint32_t> param_nodes;
        static vector<Node*> node_list;
        static uint32_t num_params;
        static unordered_map<Node*, Tensor> fwd_cache;
        static unordered_map<Node*, Tensor> gradients;
        static bool is_batched;

        static void init();
        static void add_param_node(Node *node);
        static uint32_t get_param_node_id(Node *node);
        static uint32_t get_num_params();
        static void reset_cache();
        static void dealloc();
};


class AdamOptim {
    private:
        uint32_t num_params;
        Tensor *m;
        Tensor *v;
        float beta_1;
        float beta_2;
        float epsilon;
        uint32_t iter;
        float alpha;
    public:
        AdamOptim(const uint32_t num_params, const float learning_rate);
        ~AdamOptim();
        Tensor *optimize(Tensor *curr_values, Tensor *gradients);
};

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
Tensor get_ones(const Tensor &ref);
Tensor get_zeros(const Tensor &ref);

Tensor transpose(const Tensor &a, const uint32_t axis_a, const uint32_t axis_b);
Tensor op_tensor(const Tensor &a, const Tensor &b, const std::string op);
Tensor dotp(const Tensor &a, const Tensor &b);
Tensor add(const Tensor &a, const Tensor &b);
Tensor subtract(const Tensor &a, const Tensor &b);
Tensor mul(const Tensor &a, const Tensor &b);
Tensor div(const Tensor &a, const Tensor &b);
Tensor *prod(Tensor *a, Tensor *b, const uint32_t a_rows, const uint32_t a_cols, const uint32_t b_rows, const uint32_t b_cols);
Tensor gemm(const Tensor &a, const Tensor &b, const Tensor &c, const float alpha, const float beta);
Tensor softmax(const Tensor &a, const uint32_t axis);
Tensor leakyrelu(const Tensor &a, const float alpha);
Tensor mse(const Tensor &pred, const Tensor &actual);
Tensor cat_cross_ent(const Tensor &pred, const Tensor &actual);
Tensor bin_cross_ent(const Tensor &pred, const Tensor &actual);
Tensor power(const Tensor &a, const float power);
Tensor axis_sum(const Tensor &a, const uint32_t axis);
Tensor mul_constant(const Tensor &a, const float constant);
Tensor batched_dotp(const Tensor &a, const Tensor &b);
Tensor axis_mean(const Tensor &a, const uint32_t axis);

#endif
