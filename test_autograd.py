"""Example models and a training loop for the pyautograd bindings.

Run from the directory containing the built extension (or after installing the wheel)::

    python test_autograd.py

The ``__main__`` block trains the classification model with Adam on synthetic data.
The ``test_*`` functions only *build* a graph and return its loss node; they are
reusable model definitions, not assertion-based unit tests.
"""
# Compiled Cython extension (build with `python setup.py build_ext --inplace` or install the wheel).
import pyautograd
from pyautograd import AG_Node, AG_ParameterNode, AG_InputNode, AG_OutputNode, AG_ConstantNode, AG_SumNode, AG_SubNode, AG_MulNode, AG_DotpNode, AG_TransposeNode, AG_SoftmaxNode, AG_LeakyReluNode, AG_MSENode, AG_CategoricalCrossEntropyNode, AG_BinaryCrossEntropyNode, AG_AdamOptimizer, AG_GraphContext, py_axis_mean, py_backpropagate
import numpy as np

def test_model():
    """Two-branch sequence model (shapes mirror the C++ test_network demo).

    Each input (batch, 128, T) is transposed, projected by its own (128, 64) parameter,
    the two branches are summed, passed through a leaky ReLU and a softmax over the last
    axis, and scored against the target with MSE.

    Returns:
        AG_MSENode: loss node (root of the graph).
    """
    # Always reset the global graph state before defining a new model.
    AG_GraphContext.init()

    # Trainable weights (initialised ~ N(0,1) on the first forward pass).
    p0 = AG_ParameterNode((128,64))
    p1 = AG_ParameterNode((128,64))

    # Placeholders: data enters through forward([...inputs...], [...targets...]).
    inp0 = AG_InputNode()
    inp1 = AG_InputNode()
    out = AG_OutputNode()

    # Build the graph node by node.
    u0 = AG_TransposeNode(inp0, 1, 2)
    u1 = AG_TransposeNode(inp1, 1, 2)
    u2 = AG_DotpNode(u0, p0)
    u3 = AG_DotpNode(u1, p1)
    u4 = AG_SumNode(u2, u3)
    u5 = AG_LeakyReluNode(u4, 0.01)
    pred = AG_SoftmaxNode(u5, 2)
    loss = AG_MSENode(pred, out)

    return loss

def test_regression():
    """Two-layer MLP regression: x(128) -> 64 -> leaky ReLU -> 32, trained with MSE.

    Returns:
        AG_MSENode: loss node; feed inputs of shape (batch, 128) and targets (batch, 32).
    """
    # Always reset the global graph state before defining a new model.
    AG_GraphContext.init()

    # Trainable weights (initialised ~ N(0,1) on the first forward pass).
    p0 = AG_ParameterNode((128,64))
    p1 = AG_ParameterNode((64,32))

    # Placeholders: data enters through forward([...inputs...], [...targets...]).
    inp = AG_InputNode()
    out = AG_OutputNode()

    # Layer 1 -> activation -> layer 2 (-> head); each call adds a node to the graph.
    u0 = AG_DotpNode(inp, p0)
    u1 = AG_LeakyReluNode(u0, 0.01)
    u2 = AG_DotpNode(u1, p1)
    u3 = AG_MSENode(u2, out)

    return u3


def test_classification(num_classes):
    """Two-layer MLP classifier: x(128) -> 64 -> leaky ReLU -> num_classes -> softmax,
    trained with categorical cross-entropy.

    Args:
        num_classes: number of output classes (width of the last layer).

    Returns:
        AG_CategoricalCrossEntropyNode: loss node; targets must be one-hot (batch, num_classes).
    """
    # Always reset the global graph state before defining a new model.
    AG_GraphContext.init()

    # Trainable weights (initialised ~ N(0,1) on the first forward pass).
    p0 = AG_ParameterNode((128,64))
    p1 = AG_ParameterNode((64,num_classes))

    # Placeholders: data enters through forward([...inputs...], [...targets...]).
    inp = AG_InputNode()
    out = AG_OutputNode()

    # Layer 1 -> activation -> layer 2 (-> head); each call adds a node to the graph.
    u0 = AG_DotpNode(inp, p0)
    u1 = AG_LeakyReluNode(u0, 0.01)
    u2 = AG_DotpNode(u1, p1)
    u3 = AG_SoftmaxNode(u2, 1)
    u4 = AG_CategoricalCrossEntropyNode(u3, out)

    return u4


if __name__ == "__main__":
    # Synthetic data set / hyper-parameters.
    n = 10000
    batch_size = 256
    epochs = 100
    num_classes = 5

    # Random features; one-hot labels for random classes.
    x = np.random.normal(0, 1, (n,128)).astype(np.float32)
    z = np.random.randint(0, num_classes, size=(n,))
    y = np.zeros(shape=(n, num_classes), dtype=np.float32)
    y[np.arange(n), z] = 1.0

    # Build the model and the Adam optimiser (must be created after the graph).
    model = test_classification(num_classes)

    optim = AG_AdamOptimizer(1.0e-3)
    num_params = AG_GraphContext.get_num_params()

    # Training loop: mini-batches -> forward -> backward -> average gradients over batch -> Adam step.
    for epoch in range(epochs):
        model_out = None
        for batch in range(0, n, batch_size):
            # Free the previous batch's cached activations/gradients.
            AG_GraphContext.reset_cache()
            batch_inp = x[batch:min(n, batch+batch_size)]
            batch_oup = y[batch:min(n, batch+batch_size)]

            # Forward pass: returns the per-sample loss, shape (batch, 1).
            model_out = model.forward([batch_inp], [batch_oup])
            # Backward pass: one gradient per parameter, each with a leading batch axis.
            grads = py_backpropagate(model)

            # Average the per-sample gradients over the batch before the optimiser step.
            for p in range(num_params):
                grads[p] = py_axis_mean(grads[p], 0)

            optim.optimize(grads)

        # Report the mean loss of the last mini-batch of the epoch.
        if model_out is not None:
            epoch_loss = py_axis_mean(model_out, 0)
            print(f"Loss at epoch={epoch} : {epoch_loss[0]}")

    # Release nodes and tensors held by the context.
    AG_GraphContext.dealloc()
