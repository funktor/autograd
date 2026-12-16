import pyautograd
from pyautograd import AG_Node, AG_ParameterNode, AG_ConstantNode, AG_SumNode, AG_SubNode, AG_MulNode, AG_DotpNode, AG_TransposeNode, AG_SoftmaxNode, AG_LeakyReluNode, AG_MSENode, AG_CategoricalCrossEntropyNode, AG_BinaryCrossEntropyNode, AG_AdamOptimizer, AG_GraphContext, py_axis_mean, py_backpropagate
import numpy as np

AG_GraphContext.init()

batch_size = 32

p0 = AG_ParameterNode()
p1 = AG_ParameterNode()

params_0 = np.random.normal(0,1,(128,64)).astype(np.float32)
params_1 = np.random.normal(0,1,(128,64)).astype(np.float32)

inp0 = AG_ConstantNode(np.random.normal(0, 1, (batch_size,128,32)).astype(np.float32))
inp1 = AG_ConstantNode(np.random.normal(0, 1, (batch_size,128,32)).astype(np.float32))
out = AG_ConstantNode(np.random.normal(0, 1, (batch_size,32,64)).astype(np.float32))

u0 = AG_TransposeNode(inp0, 1, 2)
u1 = AG_TransposeNode(inp1, 1, 2)
u2 = AG_DotpNode(u0, p0)
u3 = AG_DotpNode(u1, p1)
u4 = AG_SumNode(u2, u3)
u5 = AG_LeakyReluNode(u4, 0.01)
u6 = AG_SoftmaxNode(u5, 2)
u7 = AG_MSENode(u6, out)

optim = AG_AdamOptimizer(1.0e-3)
params = [params_0, params_1]

for epoch in range(100):
    AG_GraphContext.reset_cache()
    res = u7.forward(params)
    g = py_axis_mean(res, 0)
    print(f"Loss at epoch={epoch} : {g[0]}")

    grads = py_backpropagate(u7)
    grads[0] = py_axis_mean(grads[0], 0)
    grads[1] = py_axis_mean(grads[1], 0)

    params = optim.optimize(params, grads)

AG_GraphContext.dealloc()
