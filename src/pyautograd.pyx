# distutils: language = c++
# cython: language_level=3
# cython: c_string_type=unicode, c_string_encoding=utf8

from libc.stdint cimport uint32_t, int32_t
import numpy as np
cimport numpy as cnp
from libcpp.unordered_map cimport unordered_map
from libcpp.vector cimport vector
from libcpp cimport bool

cdef extern from "autograd.h":
    cdef struct Tensor:
        uint32_t *shape
        float *values
        uint32_t num_dims
        float scalar

    cdef cppclass Node:
        Node() except +
        int32_t param_id
        bool is_param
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




# cdef class PyLSH:
#     cdef int64_t hash_size
#     cdef int64_t ndim
#     cdef int64_t ntables
#     cdef LSH* lsh

#     def __cinit__(self, hash_size, ndim, ntables):
#         self.lsh = new LSH(hash_size, ndim, ntables)

#     def fit(
#         self,
#         cnp.ndarray[cnp.float32_t, ndim=2, mode='c'] embeddings,
#         int64_t num_rows
#     ):

#         cdef float *embeddings_arr = &embeddings[0,0]
#         self.lsh.fit(&embeddings_arr[0], num_rows)


#     def query(
#         self,
#         list words,
#         cnp.ndarray[cnp.float32_t, ndim=2, mode='c'] embeddings,
#         cnp.ndarray[cnp.float32_t, ndim=1, mode='c'] query_embedding,
#         int64_t num_rows,
#         int64_t k
#     ):
#         cdef float *embeddings_arr = &embeddings[0,0]
#         cdef float *query_embedding_arr = &query_embedding[0]
#         cdef KNN_OUT *knn = self.lsh.query(&embeddings_arr[0], &query_embedding_arr[0], num_rows, k)

#         out = []
#         for i in range(k):
#             if knn[i].idx < len(words):
#                 print(words[knn[i].idx], knn[i].score)
#                 out += [(words[knn[i].idx], knn[i].score)]

#         return out

# cdef class PyKMeans:
#     cdef int64_t nclusters
#     cdef int64_t ndim
#     cdef KMeans* kmeans

#     def __cinit__(self, nclusters, ndim):
#         self.kmeans = new KMeans()
#         self.kmeans.initialize(nclusters, ndim)

#     def fit(
#         self,
#         cnp.ndarray[cnp.float32_t, ndim=2, mode='c'] vectors,
#         int64_t n,
#         int64_t num_epochs
#     ):
#         cdef float *vectors_arr = &vectors[0,0]
#         cdef KMeansObject out = self.kmeans.fit(&vectors_arr[0], n, num_epochs)

#         assignments = [-1]*n
#         for i in range(n):
#             assignments[i] = out.assignments[i]

#         return assignments

#     def predict(
#         self,
#         cnp.ndarray[cnp.float32_t, ndim=2, mode='c'] vectors,
#         int64_t n
#     ):
#         cdef float *vectors_arr = &vectors[0,0]
#         cdef KMeansObject out = self.kmeans.predict(&vectors_arr[0], n)

#         assignments = [-1]*n
#         for i in range(n):
#             assignments[i] = out.assignments[i]

#         cost = 0.0
#         for i in range(n):
#             cost += out.min_cost[i]

#         return assignments, cost


# cdef class PyPQ:
#     cdef int64_t num_clusters
#     cdef int64_t ndim
#     cdef int64_t num_partitions
#     cdef PQ* pq

#     def __cinit__(self, num_clusters, ndim, num_partitions, n_epochs):
#         self.pq = new PQ(num_clusters, ndim, num_partitions, n_epochs)

#     def fit(
#         self,
#         cnp.ndarray[cnp.float32_t, ndim=2, mode='c'] embeddings,
#         int64_t num_rows
#     ):

#         cdef float *embeddings_arr = &embeddings[0,0]
#         self.pq.fit(&embeddings_arr[0], num_rows)


#     def query(
#         self,
#         list words,
#         cnp.ndarray[cnp.float32_t, ndim=2, mode='c'] embeddings,
#         cnp.ndarray[cnp.float32_t, ndim=1, mode='c'] query_embedding,
#         int64_t num_rows,
#         int64_t k
#     ):
#         cdef float *embeddings_arr = &embeddings[0,0]
#         cdef float *query_embedding_arr = &query_embedding[0]
#         cdef KNN_OUT *knn = self.pq.query(&embeddings_arr[0], &query_embedding_arr[0], num_rows, k)

#         out = []
#         for i in range(k):
#             if knn[i].idx < len(words):
#                 print(words[knn[i].idx], knn[i].score)
#                 out += [(words[knn[i].idx], knn[i].score)]

#         return out
