# distutils: language = c++
# cython: language_level=3
# cython: c_string_type=unicode, c_string_encoding=utf8

# ---------------------------------------------------------------------------
# pyautograd - Cython bindings for the C++ autograd library (autograd.h / autograd.cpp).
#
# Python usage sketch:
#     AG_GraphContext.init()                       # reset global state
#     p  = AG_ParameterNode((128, 64))             # trainable weights
#     x  = AG_InputNode(); y = AG_OutputNode()     # placeholders for data / targets
#     h  = AG_LeakyReluNode(AG_DotpNode(x, p), 0.01)
#     loss = AG_MSENode(h, y)                      # root of the graph
#     loss.forward([x_batch], [y_batch])           # forward pass
#     grads = py_backpropagate(loss)               # one gradient per parameter
#     AG_AdamOptimizer(1e-3).optimize([py_axis_mean(g, 0) for g in grads])
#
# Memory model: C++ nodes are created with `new` by the wrappers and live until the graph
# context is torn down (the wrappers do not currently delete them). Tensors crossing the
# boundary are deep-copied (numpy <-> C++), so Python arrays are never aliased by the C++
# side. The AG_AdamOptimizer wrapper does delete its C++ optimiser in __dealloc__.
# ---------------------------------------------------------------------------

from libc.stdint cimport uint32_t, int32_t
import numpy as np
cimport numpy as cnp
from libcpp.unordered_map cimport unordered_map
from libcpp.vector cimport vector
from libcpp cimport bool
from libc.stdlib cimport malloc, free
from libc.string cimport memcpy
from libcpp.utility cimport pair
from cython.operator cimport dereference as deref

# C++ declarations imported from autograd.h (Tensor, Node, GraphContext, helper functions).
cdef extern from "autograd.h":
    Tensor axis_mean(const Tensor &a, const uint32_t axis)
    Tensor create_tensor_from_values(const uint32_t *shape, const float *values, const uint32_t num_dims)
    void delete_tensor(Tensor &tensor)

    cdef struct Tensor:
        uint32_t *shape
        float *values
        uint32_t num_dims
        float scalar

    cdef cppclass Node:
        Node() except +
        Tensor forward(Tensor *inputs, Tensor *outputs, const uint32_t num_inputs, const uint32_t num_outputs)
        void backward(const Tensor &vjp)
        void backward()

    cdef cppclass GraphContext:
        @staticmethod
        void init()

        @staticmethod
        uint32_t get_num_params()

        @staticmethod
        Node* get_node_from_param_id(const uint32_t param_id)

        @staticmethod
        void reset_cache()

        @staticmethod
        void dealloc()

# Cython cannot declare static data members inside a cppclass, so expose them
# as namespace-scoped variables (emitted as GraphContext::<name>).
ctypedef Node* NodePtr

# AdamOptim declaration (the optimiser lives in optimizer.cpp).
cdef extern from "autograd.h":
    cdef cppclass AdamOptim:
        AdamOptim(const float learning_rate)
        AdamOptim() except +
        void optimize(Tensor *gradients)

# Helpers that must use the C++ allocator (new[]/delete[]), because the C++
# side (GraphContext::reset_cache, AdamOptim, ...) frees tensors with delete[].
cdef extern from *:
    """
    inline void free_cpp_tensor(Tensor &t) {
        delete[] t.shape;
        delete[] t.values;
        t.shape = nullptr;
        t.values = nullptr;
    }
    inline void free_cpp_tensor_array(Tensor *t) { delete[] t; }
    inline Tensor to_cpp_owned_tensor(const Tensor &t) {
        Tensor o;
        o.num_dims = t.num_dims;
        o.scalar = t.scalar;
        o.shape = new uint32_t[t.num_dims];
        std::memcpy(o.shape, t.shape, t.num_dims * sizeof(uint32_t));
        uint32_t n = get_total_shape(t);
        o.values = new float[n];
        std::memcpy(o.values, t.values, n * sizeof(float));
        return o;
    }
    """
    void free_cpp_tensor(Tensor &t)
    void free_cpp_tensor_array(Tensor *t)
    Tensor to_cpp_owned_tensor(const Tensor &t)

# Node classes are defined inside autograd.cpp (no header), so that file is included textually here.
cdef extern from "autograd.cpp":
    cdef cppclass ParameterNode(Node):
        ParameterNode(uint32_t *shape, const uint32_t num_dims)
        ParameterNode() except +

    cdef cppclass InputNode(Node):
        InputNode() except +

    cdef cppclass OutputNode(Node):
        OutputNode() except +

    cdef cppclass ConstantNode(Node):
        Tensor constant_value
        ConstantNode() except +
        ConstantNode(Tensor &constant_value)

    cdef cppclass SumNode(Node):
        SumNode() except +
        SumNode(Node &u, Node &v)

    cdef cppclass SubNode(Node):
        SubNode() except +
        SubNode(Node &u, Node &v)

    cdef cppclass MulNode(Node):
        MulNode() except +
        MulNode(Node &u, Node &v)

    cdef cppclass DotpNode(Node):
        DotpNode() except +
        DotpNode(Node &u, Node &v)

    cdef cppclass TransposeNode(Node):
        TransposeNode() except +
        TransposeNode(Node &u, const uint32_t axis_a, const uint32_t axis_b)

    cdef cppclass SoftmaxNode(Node):
        SoftmaxNode() except +
        SoftmaxNode(Node &u, const uint32_t axis)

    cdef cppclass LeakyReluNode(Node):
        LeakyReluNode() except +
        LeakyReluNode(Node &u, const float alpha)

    cdef cppclass MSENode(Node):
        MSENode() except +
        MSENode(Node &u, Node &v)

    cdef cppclass CategoricalCrossEntropyNode(Node):
        CategoricalCrossEntropyNode() except +
        CategoricalCrossEntropyNode(Node &u, Node &v)

    cdef cppclass BinaryCrossEntropyNode(Node):
        BinaryCrossEntropyNode() except +
        BinaryCrossEntropyNode(Node &u, Node &v)

    # Runs the backward pass; returns a new[] array of num_params gradient tensors.
    Tensor *backpropagate(Node &root)


cdef Tensor convert_numpy_array_to_tensor(cnp.ndarray arr_in):
    """Deep-copy a NumPy array into a newly allocated C++ Tensor.

    The copy goes through create_tensor_from_values() so the buffers match the
    new[]/delete[] convention used by the C++ side.

    Args:
        arr_in: any array-like ndarray; it is converted to contiguous float32 first.

    Returns:
        Tensor owning new[]-allocated shape/values; release with free_tensor().
    """
    cdef cnp.ndarray arr = np.ascontiguousarray(arr_in, dtype=np.float32)
    cdef uint32_t num_dims = arr.ndim

    cdef uint32_t *shape = <uint32_t*>malloc(num_dims * sizeof(uint32_t))
    cdef uint32_t i
    for i in range(num_dims):
        shape[i] = arr.shape[i]

    cdef Tensor out = create_tensor_from_values(shape, <float*>arr.data, num_dims)
    free(shape)
    return out


cdef void free_tensor(Tensor t):
    """Release a Tensor's shape and values buffers (delete[] via delete_tensor).
    """
    delete_tensor(t)


cdef void free_tensors(Tensor *ts, size_t n):
    """Free `n` tensors and then the malloc'd array holding them.

    Args:
        ts: array allocated with malloc() (e.g. by convert_numpy_arrays_to_tensors).
        n: number of tensors in the array.
    """
    cdef uint32_t i
    for i in range(n):
        free_tensor(ts[i])
    free(ts)


cdef Tensor *convert_numpy_arrays_to_tensors(arrs) except NULL:
    """Convert a sequence of ndarrays into a malloc'd array of Tensors.

    Raises on failure after releasing everything converted so far.

    Args:
        arrs: sequence of numpy arrays.

    Returns:
        pointer to len(arrs) tensors (release with free_tensors()).
    """
    cdef size_t n = len(arrs)
    cdef Tensor *out = <Tensor *>malloc((n if n > 0 else 1) * sizeof(Tensor))
    if out == NULL:
        raise MemoryError()
    cdef size_t i = 0
    try:
        for i in range(n):
            arr:cnp.ndarray = arrs[i]
            out[i] = convert_numpy_array_to_tensor(arr)
    except BaseException:
        # Release the tensors converted so far (indices [0, i)) and the array.
        free_tensors(out, i)
        raise

    return out


cdef Tensor vjp_to_tensor(cnp.ndarray vjp):
    """Convert a Python vjp (upstream gradient) array to a Tensor for Node.backward().

    Args:
        vjp: ndarray of shape (batch, features).

    Returns:
        Tensor whose buffers are handed to the C++ gradient table, which frees them in reset_cache().
    """
    return convert_numpy_array_to_tensor(vjp)

cdef object tensor_to_numpy(Tensor *tensor):
    """Copy a C Tensor into a new float32 NumPy array.

    Does not take ownership: the tensor must still be freed by whoever owns it.
    """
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
    """Mean of an array along one axis, computed by the C++ kernel.

    Typically used as py_axis_mean(grad, 0) to average per-sample gradients over the batch.

    Args:
        arr: input ndarray.
        axis: axis to average over (removed from the result).

    Returns:
        float32 ndarray with one dimension fewer.
    """
    cdef Tensor a = convert_numpy_array_to_tensor(arr)
    cdef Tensor out = axis_mean(a, axis)
    free_tensor(a)
    return tensor_to_numpy(&out)


cdef object run_forward(Node *node, inputs, outputs):
    """Shared implementation of every node's forward().

    The numpy inputs are deep-copied into temporary Tensors for the call.

    Args:
        node: C++ node to evaluate.
        inputs: list of ndarrays, one per AG_InputNode (indexed by input id).
        outputs: list of ndarrays, one per AG_OutputNode (target ids).

    Returns:
        NumPy copy of the node's value.
    """
    inp_tensors = convert_numpy_arrays_to_tensors(inputs)
    out_tensors = convert_numpy_arrays_to_tensors(outputs)
    cdef Tensor result = node.forward(inp_tensors, out_tensors, len(inputs), len(outputs))
    return tensor_to_numpy(&result)

cdef class AG_Node:
    """Base class of all graph-node wrappers; holds the underlying C++ Node*.

    The C++ node is allocated by the concrete subclass constructor. Note that the
    wrapper does not delete it when garbage-collected.
    """
    # Pointer to the C++ node (NULL until a subclass constructs it).
    cdef Node* node

    def __cinit__(self):
        """Start with no C++ node attached."""
        self.node = NULL

cdef class AG_ParameterNode(AG_Node):
    """Trainable weights; see AG_AdamOptimizer. Registered globally in creation order (param id)."""
    def __cinit__(self, shape:tuple):
        """Create a trainable parameter.

        Args:
            shape: tuple of ints, e.g. (128, 64). Values are initialised ~ N(0, 1) on first forward().
        """
        cdef uint32_t num_dims = len(shape)
        cdef size_t num_bytes_shape = num_dims * sizeof(uint32_t)
        cdef uint32_t *out_shape = <uint32_t*>malloc(num_bytes_shape)
        cdef uint32_t i
        for i in range(num_dims):
            out_shape[i] = shape[i]

        self.node = new ParameterNode(out_shape, num_dims)

cdef class AG_InputNode(AG_Node):
    """Placeholder for the i-th array in the `inputs` list given to forward()."""
    def __cinit__(self):
        """Create an input placeholder; its id is the order of creation (0, 1, ...)."""
        self.node = new InputNode()

cdef class AG_OutputNode(AG_Node):
    """Placeholder for the i-th array in the `outputs` (targets) list given to forward()."""
    def __cinit__(self):
        """Create a target placeholder; its id is the order of creation (0, 1, ...)."""
        self.node = new OutputNode()

cdef class AG_ConstantNode(AG_Node):
    """Fixed (non-trainable) tensor node."""
    def __cinit__(self, value):
        """Create a constant node.

        Args:
            value: ndarray copied into the node and freed with it.
        """
        self.node = new ConstantNode(convert_numpy_array_to_tensor(value))

cdef class AG_SumNode(AG_Node):
    """Element-wise u + v (broadcasting)."""
    def __cinit__(self, AG_Node node_u, AG_Node node_v):
        """Create the node.

        Args:
            node_u: first operand node.
            node_v: second operand node.
        """
        self.node = new SumNode(node_u.node[0], node_v.node[0])

    def forward(self, inputs, outputs):
        """Evaluate this node (and its operands) on a batch.

        Args:
            inputs: list of ndarrays, one per AG_InputNode.
            outputs: list of ndarrays, one per AG_OutputNode.

        Returns:
            ndarray with this node's value (for a loss node: per-sample loss, shape (batch, 1)).
        """
        return run_forward(self.node, inputs, outputs)

    def backward(self, cnp.ndarray vjp):
        """Propagate an upstream gradient through this node.

        Args:
            vjp: ndarray of shape (batch, features) with the gradient w.r.t. this node's output.
        """
        return self.node.backward(vjp_to_tensor(vjp))


cdef class AG_SubNode(AG_Node):
    """Element-wise u - v (broadcasting)."""
    def __cinit__(self, AG_Node node_u, AG_Node node_v):
        """Create the node.

        Args:
            node_u: first operand node.
            node_v: second operand node.
        """
        self.node = new SubNode(node_u.node[0], node_v.node[0])

    def forward(self, inputs, outputs):
        """Evaluate this node (and its operands) on a batch.

        Args:
            inputs: list of ndarrays, one per AG_InputNode.
            outputs: list of ndarrays, one per AG_OutputNode.

        Returns:
            ndarray with this node's value (for a loss node: per-sample loss, shape (batch, 1)).
        """
        return run_forward(self.node, inputs, outputs)

    def backward(self, cnp.ndarray vjp):
        """Propagate an upstream gradient through this node.

        Args:
            vjp: ndarray of shape (batch, features) with the gradient w.r.t. this node's output.
        """
        return self.node.backward(vjp_to_tensor(vjp))


cdef class AG_MulNode(AG_Node):
    """Element-wise u * v (broadcasting)."""
    def __cinit__(self, AG_Node node_u, AG_Node node_v):
        """Create the node.

        Args:
            node_u: first operand node.
            node_v: second operand node.
        """
        self.node = new MulNode(node_u.node[0], node_v.node[0])

    def forward(self, inputs, outputs):
        """Evaluate this node (and its operands) on a batch.

        Args:
            inputs: list of ndarrays, one per AG_InputNode.
            outputs: list of ndarrays, one per AG_OutputNode.

        Returns:
            ndarray with this node's value (for a loss node: per-sample loss, shape (batch, 1)).
        """
        return run_forward(self.node, inputs, outputs)

    def backward(self, cnp.ndarray vjp):
        """Propagate an upstream gradient through this node.

        Args:
            vjp: ndarray of shape (batch, features) with the gradient w.r.t. this node's output.
        """
        return self.node.backward(vjp_to_tensor(vjp))


cdef class AG_DotpNode(AG_Node):
    """Matrix/tensor product u . v; v must be an AG_ParameterNode."""
    def __cinit__(self, AG_Node node_u, AG_Node node_v):
        """Create the node.

        Args:
            node_u: first operand node.
            node_v: second operand node.
        """
        self.node = new DotpNode(node_u.node[0], node_v.node[0])

    def forward(self, inputs, outputs):
        """Evaluate this node (and its operands) on a batch.

        Args:
            inputs: list of ndarrays, one per AG_InputNode.
            outputs: list of ndarrays, one per AG_OutputNode.

        Returns:
            ndarray with this node's value (for a loss node: per-sample loss, shape (batch, 1)).
        """
        return run_forward(self.node, inputs, outputs)

    def backward(self, cnp.ndarray vjp):
        """Propagate an upstream gradient through this node.

        Args:
            vjp: ndarray of shape (batch, features) with the gradient w.r.t. this node's output.
        """
        return self.node.backward(vjp_to_tensor(vjp))


cdef class AG_TransposeNode(AG_Node):
    """Swap axes (axis_a, axis_b) of u; the batch axis 0 cannot be swapped."""
    def __cinit__(self, AG_Node node_u, uint32_t axis_a, uint32_t axis_b):
        """Create the node.

        Args:
            node_u: first operand node.
            axis_a: first axis.
            axis_b: second axis.
        """
        self.node = new TransposeNode(node_u.node[0], axis_a, axis_b)

    def forward(self, inputs, outputs):
        """Evaluate this node (and its operands) on a batch.

        Args:
            inputs: list of ndarrays, one per AG_InputNode.
            outputs: list of ndarrays, one per AG_OutputNode.

        Returns:
            ndarray with this node's value (for a loss node: per-sample loss, shape (batch, 1)).
        """
        return run_forward(self.node, inputs, outputs)

    def backward(self, cnp.ndarray vjp):
        """Propagate an upstream gradient through this node.

        Args:
            vjp: ndarray of shape (batch, features) with the gradient w.r.t. this node's output.
        """
        return self.node.backward(vjp_to_tensor(vjp))


cdef class AG_SoftmaxNode(AG_Node):
    """Softmax of u along `axis` (not the batch axis)."""
    def __cinit__(self, AG_Node node_u, uint32_t axis):
        """Create the node.

        Args:
            node_u: operand node.
            axis: axis to normalise over.
        """
        self.node = new SoftmaxNode(node_u.node[0], axis)

    def forward(self, inputs, outputs):
        """Evaluate this node (and its operands) on a batch.

        Args:
            inputs: list of ndarrays, one per AG_InputNode.
            outputs: list of ndarrays, one per AG_OutputNode.

        Returns:
            ndarray with this node's value (for a loss node: per-sample loss, shape (batch, 1)).
        """
        return run_forward(self.node, inputs, outputs)

    def backward(self, cnp.ndarray vjp):
        """Propagate an upstream gradient through this node.

        Args:
            vjp: ndarray of shape (batch, features) with the gradient w.r.t. this node's output.
        """
        return self.node.backward(vjp_to_tensor(vjp))


cdef class AG_LeakyReluNode(AG_Node):
    """Leaky ReLU of u with negative slope `alpha`."""
    def __cinit__(self, AG_Node node_u, float alpha):
        """Create the node.

        Args:
            node_u: operand node.
            alpha: slope for negative inputs.
        """
        self.node = new LeakyReluNode(node_u.node[0], alpha)

    def forward(self, inputs, outputs):
        """Evaluate this node (and its operands) on a batch.

        Args:
            inputs: list of ndarrays, one per AG_InputNode.
            outputs: list of ndarrays, one per AG_OutputNode.

        Returns:
            ndarray with this node's value (for a loss node: per-sample loss, shape (batch, 1)).
        """
        return run_forward(self.node, inputs, outputs)

    def backward(self, cnp.ndarray vjp):
        """Propagate an upstream gradient through this node.

        Args:
            vjp: ndarray of shape (batch, features) with the gradient w.r.t. this node's output.
        """
        return self.node.backward(vjp_to_tensor(vjp))


cdef class AG_MSENode(AG_Node):
    """Loss node: per-sample squared error between prediction node_u and target node_v."""
    def __cinit__(self, AG_Node node_u, AG_Node node_v):
        """Create the node.

        Args:
            node_u: first operand node.
            node_v: second operand node.
        """
        self.node = new MSENode(node_u.node[0], node_v.node[0])

    def forward(self, inputs, outputs):
        """Evaluate this node (and its operands) on a batch.

        Args:
            inputs: list of ndarrays, one per AG_InputNode.
            outputs: list of ndarrays, one per AG_OutputNode.

        Returns:
            ndarray with this node's value (for a loss node: per-sample loss, shape (batch, 1)).
        """
        return run_forward(self.node, inputs, outputs)

    def backward(self):
        """Start backpropagation from this loss node (call after forward()); gradients are stored in the context."""
        return self.node.backward()


cdef class AG_CategoricalCrossEntropyNode(AG_Node):
    """Loss node: per-sample categorical cross-entropy (node_u = probabilities, node_v = one-hot targets)."""
    def __cinit__(self, AG_Node node_u, AG_Node node_v):
        """Create the node.

        Args:
            node_u: first operand node.
            node_v: second operand node.
        """
        self.node = new CategoricalCrossEntropyNode(node_u.node[0], node_v.node[0])

    def forward(self, inputs, outputs):
        """Evaluate this node (and its operands) on a batch.

        Args:
            inputs: list of ndarrays, one per AG_InputNode.
            outputs: list of ndarrays, one per AG_OutputNode.

        Returns:
            ndarray with this node's value (for a loss node: per-sample loss, shape (batch, 1)).
        """
        return run_forward(self.node, inputs, outputs)

    def backward(self):
        """Start backpropagation from this loss node (call after forward()); gradients are stored in the context."""
        return self.node.backward()


cdef class AG_BinaryCrossEntropyNode(AG_Node):
    """Loss node: per-sample binary cross-entropy (node_u = probabilities, node_v = 0/1 targets)."""
    def __cinit__(self, AG_Node node_u, AG_Node node_v):
        """Create the node.

        Args:
            node_u: first operand node.
            node_v: second operand node.
        """
        self.node = new BinaryCrossEntropyNode(node_u.node[0], node_v.node[0])

    def forward(self, inputs, outputs):
        """Evaluate this node (and its operands) on a batch.

        Args:
            inputs: list of ndarrays, one per AG_InputNode.
            outputs: list of ndarrays, one per AG_OutputNode.

        Returns:
            ndarray with this node's value (for a loss node: per-sample loss, shape (batch, 1)).
        """
        return run_forward(self.node, inputs, outputs)

    def backward(self):
        """Start backpropagation from this loss node (call after forward()); gradients are stored in the context."""
        return self.node.backward()


cdef class AG_AdamOptimizer:
    """Adam optimiser over all AG_ParameterNodes created since the last AG_GraphContext.init().

    Create it after the graph is built.
    """
    cdef AdamOptim* adam

    def __cinit__(self, float learning_rate):
        """Create the optimiser.

        Args:
            learning_rate: Adam step size (alpha).
        """
        self.adam = new AdamOptim(learning_rate)

    def __dealloc__(self):
        """Delete the C++ optimiser (releases its moment buffers)."""
        if self.adam != NULL:
            del self.adam
            self.adam = NULL

    def optimize(self, grads):
        """Apply one Adam step to every parameter.

        Args:
            grads: list with one ndarray per parameter, in parameter-creation order,
            each shaped like its parameter (i.e. already averaged over the batch).
        """
        cdef uint32_t n = GraphContext.get_num_params()
        cdef Tensor *gradient_tensors = <Tensor*>malloc((n if n > 0 else 1) * sizeof(Tensor))
        cdef uint32_t i
        for i in range(n):
            gradient_tensors[i] = convert_numpy_array_to_tensor(grads[i])
        self.adam.optimize(gradient_tensors)
        free_tensors(gradient_tensors, n)

cdef class AG_GraphContext:
    """Static facade over the global C++ GraphContext (never instantiated)."""
    @staticmethod
    def init():
        """Reset the global graph state; call before building a new graph."""
        GraphContext.init()

    @staticmethod
    def reset_cache():
        """Free cached forward values and gradients; call before every forward pass."""
        GraphContext.reset_cache()

    @staticmethod
    def dealloc():
        """Tear down the context at the end of a run: calls GraphContext::dealloc(), which deletes the cached nodes and frees the context-owned tensors."""
        GraphContext.dealloc()

    @staticmethod
    def get_num_params():
        """Number of AG_ParameterNodes registered."""
        return GraphContext.get_num_params()


def py_backpropagate(AG_Node root):
    """Backpropagate from a loss node and return the parameter gradients.

    Average each gradient over the batch (py_axis_mean(g, 0)) before passing them to optimize().

    Args:
        root: loss node whose forward() has just been run.

    Returns:
        list of ndarrays, one per parameter (creation order), each with a leading batch axis.
    """
    cdef Tensor *out = backpropagate(root.node[0])
    cdef uint32_t n = GraphContext.get_num_params()
    cdef list res = []
    cdef uint32_t i
    for i in range(n):
        res.append(tensor_to_numpy(&out[i]))

    free_cpp_tensor_array(out)
    return res
