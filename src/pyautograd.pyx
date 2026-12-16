# distutils: language = c++
# cython: language_level=3
# cython: c_string_type=unicode, c_string_encoding=utf8

from libc.stdint cimport uint32_t, int32_t
import numpy as np
cimport numpy as cnp
from libcpp.unordered_map cimport unordered_map
from libcpp.vector cimport vector
from libcpp cimport bool
from libc.stdlib cimport malloc, free
from libc.string cimport memcpy
from libcpp.utility cimport pair

cdef extern from "autograd.h":
    Tensor axis_mean(const Tensor &a, const uint32_t axis)
    cdef struct Tensor:
        uint32_t *shape
        float *values
        uint32_t num_dims
        float scalar

    cdef cppclass Node:
        Node() except +
        int32_t param_id
        bool is_param
        bool is_constant
        Tensor forward(Tensor *inputs, const uint32_t num_params)
        void backward(const Tensor &vjp)
        void backward()

    cdef cppclass GraphContext:
        @staticmethod
        void init()

        @staticmethod
        void add_param_node(Node *node)

        @staticmethod
        uint32_t get_param_node_id(Node *node)

        @staticmethod
        uint32_t get_num_params()

        @staticmethod
        void reset_cache()

        @staticmethod
        void dealloc()

# Cython cannot declare static data members inside a cppclass, so expose them
# as namespace-scoped variables (emitted as GraphContext::<name>).
ctypedef Node* NodePtr

cdef extern from "autograd.h" namespace "GraphContext":
    unordered_map[NodePtr, uint32_t] param_nodes
    vector[NodePtr] node_list
    uint32_t num_params
    unordered_map[NodePtr, Tensor] fwd_cache
    unordered_map[NodePtr, Tensor] gradients
    bool is_batched

cdef extern from "autograd.h":
    cdef cppclass AdamOptim:
        uint32_t num_params
        Tensor *m
        Tensor *v
        float beta_1
        float beta_2
        float epsilon
        uint32_t iter
        float alpha

        AdamOptim(const uint32_t num_params, const float learning_rate)
        AdamOptim() except +
        Tensor *optimize(Tensor *curr_values, Tensor *gradients)

cdef extern from "autograd.cpp":
    cdef cppclass ParameterNode(Node):
        ParameterNode() except +

    cdef cppclass ConstantNode(Node):
        Tensor constant_value
        ConstantNode() except +
        ConstantNode(Tensor &constant_value)

    cdef cppclass SumNode(Node):
        Node *u
        Node *v
        SumNode() except +
        SumNode(Node &u, Node &v)

    cdef cppclass SubNode(Node):
        Node *u
        Node *v
        SubNode() except +
        SubNode(Node &u, Node &v)

    cdef cppclass MulNode(Node):
        Node *u
        Node *v
        MulNode() except +
        MulNode(Node &u, Node &v)

    cdef cppclass DotpNode(Node):
        Node *u
        Node *v
        DotpNode() except +
        DotpNode(Node &u, Node &v)

    cdef cppclass TransposeNode(Node):
        Node *u
        uint32_t axis_a
        uint32_t axis_b
        TransposeNode() except +
        TransposeNode(Node &u, const uint32_t axis_a, const uint32_t axis_b)

    cdef cppclass SoftmaxNode(Node):
        Node *u
        uint32_t axis
        SoftmaxNode() except +
        SoftmaxNode(Node &u, const uint32_t axis)

    cdef cppclass LeakyReluNode(Node):
        Node *u
        float alpha
        LeakyReluNode() except +
        LeakyReluNode(Node &u, const float alpha)

    cdef cppclass MSENode(Node):
        Node *u
        Node *v
        MSENode() except +
        MSENode(Node &u, Node &v)

    cdef cppclass CategoricalCrossEntropyNode(Node):
        Node *u
        Node *v
        CategoricalCrossEntropyNode() except +
        CategoricalCrossEntropyNode(Node &u, Node &v)

    cdef cppclass BinaryCrossEntropyNode(Node):
        Node *u
        Node *v
        BinaryCrossEntropyNode() except +
        BinaryCrossEntropyNode(Node &u, Node &v)

    Tensor *backpropagate(Node &root)


cdef Tensor convert_numpy_array_to_tensor(cnp.ndarray arr_in):
    cdef cnp.ndarray arr = np.ascontiguousarray(arr_in, dtype=np.float32)
    cdef uint32_t num_dims = arr.ndim

    cdef size_t num_bytes_shape = num_dims * sizeof(uint32_t)
    cdef uint32_t *shape = <uint32_t*>malloc(num_bytes_shape)
    cdef uint32_t i
    for i in range(num_dims):
        shape[i] = arr.shape[i]

    cdef uint32_t n = 1
    for i in range(num_dims):
        n *= arr.shape[i]

    cdef size_t num_bytes = n * sizeof(float)
    cdef float *values = <float*>malloc(num_bytes)
    memcpy(values, cnp.PyArray_DATA(arr), num_bytes)

    # The Tensor owns `shape` and `values`; release them with free_tensor().
    cdef Tensor out = Tensor(shape, values, num_dims, 0.0)

    return out


cdef void free_tensor(Tensor *t):
    free(t.shape)
    free(t.values)
    t.shape = NULL
    t.values = NULL


cdef void free_tensors(Tensor *ts, size_t n):
    cdef uint32_t i
    for i in range(n):
        free_tensor(&ts[i])
    free(ts)


cdef Tensor *convert_numpy_arrays_to_tensors(arrs):
    cdef Tensor *out = <Tensor *>malloc(len(arrs) * sizeof(Tensor))
    cdef uint32_t i
    for i in range(len(arrs)):
        arr:cnp.ndarray = arrs[i]
        out[i] = convert_numpy_array_to_tensor(arr)

    return out


cdef object tensor_to_numpy(Tensor *tensor):
    """Copy a C Tensor into a new NumPy float32 array (does not take ownership)."""
    cdef list shape = []
    cdef uint32_t i
    for i in range(tensor.num_dims):
        shape.append(tensor.shape[i])
    arr = np.empty(shape, dtype=np.float32)
    cdef size_t n = arr.size
    cdef float[::1] flat = arr.reshape(-1)
    if n > 0:
        memcpy(&flat[0], tensor.values, n * sizeof(float))
    return arr


def py_axis_mean(cnp.ndarray arr, uint32_t axis):
    cdef Tensor out = axis_mean(convert_numpy_array_to_tensor(arr), axis)
    return tensor_to_numpy(&out)

# ParameterNode::forward caches inputs[param_id] by value in GraphContext::fwd_cache,
# so the cached Tensor aliases our input buffers. They must stay alive until
# backward is done, i.e. until the next forward() call.
cdef Tensor *_live_inputs = NULL
cdef size_t _live_inputs_n = 0


cdef object run_forward(Node *node, inputs):
    global _live_inputs, _live_inputs_n
    if _live_inputs != NULL:
        free_tensors(_live_inputs, _live_inputs_n)
    _live_inputs_n = len(inputs)
    _live_inputs = convert_numpy_arrays_to_tensors(inputs)
    cdef Tensor result = node.forward(_live_inputs, GraphContext.get_num_params())
    return tensor_to_numpy(&result)


cdef class AG_Node:
    cdef Node* node

    def __cinit__(self):
        self.node = NULL

cdef class AG_ParameterNode(AG_Node):
    def __cinit__(self):
        self.node = new ParameterNode()

cdef class AG_ConstantNode(AG_Node):
    def __cinit__(self, value=None):
        self.node = new ConstantNode()
        if value is not None:
            self.set_value(value)

    def set_value(self, value):
        (<ConstantNode*>self.node).constant_value = convert_numpy_array_to_tensor(value)

cdef class AG_SumNode(AG_Node):
    def __cinit__(self, AG_Node node_u, AG_Node node_v):
        self.node = new SumNode(node_u.node[0], node_v.node[0])

    def forward(self, inputs):
        return run_forward(self.node, inputs)

    def backward(self, cnp.ndarray vjp):
        return self.node.backward(convert_numpy_array_to_tensor(vjp))


cdef class AG_SubNode(AG_Node):
    def __cinit__(self, AG_Node node_u, AG_Node node_v):
        self.node = new SubNode(node_u.node[0], node_v.node[0])

    def forward(self, inputs):
        return run_forward(self.node, inputs)

    def backward(self, cnp.ndarray vjp):
        return self.node.backward(convert_numpy_array_to_tensor(vjp))


cdef class AG_MulNode(AG_Node):
    def __cinit__(self, AG_Node node_u, AG_Node node_v):
        self.node = new MulNode(node_u.node[0], node_v.node[0])

    def forward(self, inputs):
        return run_forward(self.node, inputs)

    def backward(self, cnp.ndarray vjp):
        return self.node.backward(convert_numpy_array_to_tensor(vjp))


cdef class AG_DotpNode(AG_Node):
    def __cinit__(self, AG_Node node_u, AG_Node node_v):
        self.node = new DotpNode(node_u.node[0], node_v.node[0])

    def forward(self, inputs):
        return run_forward(self.node, inputs)

    def backward(self, cnp.ndarray vjp):
        return self.node.backward(convert_numpy_array_to_tensor(vjp))


cdef class AG_TransposeNode(AG_Node):
    cdef uint32_t axis_a
    cdef uint32_t axis_b

    def __cinit__(self, AG_Node node_u, uint32_t axis_a, uint32_t axis_b):
        self.node = new TransposeNode(node_u.node[0], axis_a, axis_b)

    def forward(self, inputs):
        return run_forward(self.node, inputs)

    def backward(self, cnp.ndarray vjp):
        return self.node.backward(convert_numpy_array_to_tensor(vjp))


cdef class AG_SoftmaxNode(AG_Node):
    cdef uint32_t axis

    def __cinit__(self, AG_Node node_u, uint32_t axis):
        self.node = new SoftmaxNode(node_u.node[0], axis)

    def forward(self, inputs):
        return run_forward(self.node, inputs)

    def backward(self, cnp.ndarray vjp):
        return self.node.backward(convert_numpy_array_to_tensor(vjp))


cdef class AG_LeakyReluNode(AG_Node):
    cdef float alpha

    def __cinit__(self, AG_Node node_u, float alpha):
        self.node = new LeakyReluNode(node_u.node[0], alpha)

    def forward(self, inputs):
        return run_forward(self.node, inputs)

    def backward(self, cnp.ndarray vjp):
        return self.node.backward(convert_numpy_array_to_tensor(vjp))


cdef class AG_MSENode(AG_Node):
    def __cinit__(self, AG_Node node_u, AG_Node node_v):
        self.node = new MSENode(node_u.node[0], node_v.node[0])

    def forward(self, inputs):
        return run_forward(self.node, inputs)

    def backward(self):
        return self.node.backward()


cdef class AG_CategoricalCrossEntropyNode(AG_Node):
    def __cinit__(self, AG_Node node_u, AG_Node node_v):
        self.node = new CategoricalCrossEntropyNode(node_u.node[0], node_v.node[0])

    def forward(self, inputs):
        return run_forward(self.node, inputs)

    def backward(self):
        return self.node.backward()


cdef class AG_BinaryCrossEntropyNode(AG_Node):
    def __cinit__(self, AG_Node node_u, AG_Node node_v):
        self.node = new BinaryCrossEntropyNode(node_u.node[0], node_v.node[0])

    def forward(self, inputs):
        return run_forward(self.node, inputs)

    def backward(self):
        return self.node.backward()


cdef class AG_AdamOptimizer:
    cdef AdamOptim* adam

    def __cinit__(self, float learning_rate):
        self.adam = new AdamOptim(GraphContext.get_num_params(), learning_rate)

    def optimize(self, inputs, gradients):
        cdef uint32_t n = GraphContext.get_num_params()
        cdef Tensor *input_tensors = <Tensor*>malloc(n * sizeof(Tensor))
        cdef uint32_t i

        for i in range(n):
            input_tensors[i] = convert_numpy_array_to_tensor(inputs[i])

        cdef Tensor *gradient_tensors = <Tensor*>malloc(n * sizeof(Tensor))
        for i in range(n):
            gradient_tensors[i] = convert_numpy_array_to_tensor(gradients[i])

        cdef list outputs = [None]*n
        cdef Tensor *out = self.adam.optimize(input_tensors, gradient_tensors)
        for i in range(n):
            outputs[i] = tensor_to_numpy(&out[i])

        # optimize() updates input_tensors in place and returns that same pointer,
        # so `out` must not be freed separately.
        free_tensors(input_tensors, n)
        free_tensors(gradient_tensors, n)

        return outputs

cdef class AG_GraphContext:
    @staticmethod
    def init():
        GraphContext.init()

    @staticmethod
    def reset_cache():
        GraphContext.reset_cache()

    @staticmethod
    def dealloc():
        GraphContext.dealloc()


def py_backpropagate(AG_Node root):
    cdef Tensor *out = backpropagate(root.node[0])
    cdef uint32_t n = GraphContext.get_num_params()
    cdef list res = []
    cdef uint32_t i
    for i in range(n):
        res.append(tensor_to_numpy(&out[i]))
    return res
