# autograd

A small reverse-mode automatic-differentiation library written in C++ with Python
(Cython) bindings. It builds a computation graph out of nodes (dot product, sum,
transpose, softmax, leaky ReLU, MSE / cross-entropy losses, ...), runs a forward
pass, backpropagates gradients to the trainable parameters, and updates them with Adam.

It is used for the custom DNN / ARIMA experiments in
`uber/verticals/marketplace_health/mph_anomaly_detection`.

## Layout

| Path | Purpose |
|------|---------|
| `src/autograd.h` | Public C++ interface (`Tensor`, `Node`, `GraphContext`, `AdamOptim`, kernels) |
| `src/autograd.cpp` | Graph node classes, `backpropagate()`, and the C++ demos (`test_network`, `test_train`, `main`) |
| `src/tensor.cpp` | Tensor kernels: dot product, broadcasting ops, softmax, losses, ... |
| `src/context.cpp` | Global graph state (`GraphContext`): parameters, forward cache, gradients |
| `src/optimizer.cpp` | Adam optimiser |
| `src/pyautograd.pyx` | Cython bindings (`AG_*` node wrappers, `py_backpropagate`, `py_axis_mean`, ...) |
| `src/pyautograd.cpp` | **Generated** by Cython from `pyautograd.pyx` (do not edit by hand) |
| `src/autograd` | Pre-built standalone C++ binary of the demo |
| `setup.py`, `pyproject.toml`, `MANIFEST.in` | Python packaging (builds the `pyautograd` extension) |
| `test_autograd.py` | Example models and a training loop using the Python API |
| `dist/` | Built wheel / sdist |

## Requirements

- Linux with a C++17 compiler (`g++`) and OpenMP (`-fopenmp`)
- Python 3.9 or 3.11
- Python packages: `numpy`, `Cython>=3.0`, `setuptools>=61` (and `wheel` for building wheels)

> `setup.py` currently hard-codes the GCC 12 include directory
> (`/usr/lib/gcc/x86_64-linux-gnu/12/include/`). If your compiler lives elsewhere, adjust
> `include_dirs` in `setup.py`.

All commands below are run from this directory
(`uber/verticals/marketplace_health/mph_anomaly_detection/autograd`).

## 1. Run the Python examples

### Option A - build in place (development)

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy "Cython>=3.0" setuptools wheel

python setup.py build_ext --inplace     # creates pyautograd*.so in this directory
python test_autograd.py                 # trains the classification model for 100 epochs
```

`test_autograd.py` prints one line per epoch:

```
Loss at epoch=0 : ...
```

The `test_model()`, `test_regression()` and `test_classification()` functions in that
file only *build* a model and return its loss node. Edit the `__main__` block (for
example `model = test_regression()` plus matching data shapes) to train a different one.
For a quick smoke test, reduce `n` and `epochs` at the top of the `__main__` block.

### Option B - install the wheel (see section 2)

```bash
pip install dist/autograd-0.0.1-cp311-cp311-linux_x86_64.whl
python test_autograd.py
```

### Minimal API example

```python
import numpy as np
from pyautograd import (AG_GraphContext, AG_ParameterNode, AG_InputNode, AG_OutputNode,
                        AG_DotpNode, AG_LeakyReluNode, AG_MSENode, AG_AdamOptimizer,
                        py_backpropagate, py_axis_mean)

AG_GraphContext.init()                                  # reset global state
w   = AG_ParameterNode((128, 32))                       # trainable weights
x   = AG_InputNode()                                    # data placeholder
y   = AG_OutputNode()                                   # target placeholder
loss = AG_MSENode(AG_LeakyReluNode(AG_DotpNode(x, w), 0.01), y)

optim = AG_AdamOptimizer(1e-3)                          # create after the graph is built
xb = np.random.randn(64, 128).astype(np.float32)
yb = np.random.randn(64, 32).astype(np.float32)

for step in range(10):
    AG_GraphContext.reset_cache()                       # free last step's activations/gradients
    per_sample_loss = loss.forward([xb], [yb])          # shape (batch, 1)
    grads = py_backpropagate(loss)                      # one gradient per parameter (batch axis first)
    grads = [py_axis_mean(g, 0) for g in grads]         # average over the batch
    optim.optimize(grads)                               # Adam update
    print(step, py_axis_mean(per_sample_loss, 0)[0])

AG_GraphContext.dealloc()
```

Notes on the API:

- The first axis of every activation is the batch axis.
- Gradients returned by `py_backpropagate` are per-sample (leading batch axis); average
  them with `py_axis_mean(g, 0)` before `optimize()`.
- Call `AG_GraphContext.reset_cache()` before each forward pass and
  `AG_GraphContext.init()` before building a new graph.
- Create `AG_AdamOptimizer` only after all `AG_ParameterNode`s exist.

## 2. Build the wheel

From a clean virtualenv with the build requirements installed:

```bash
pip install numpy "Cython>=3.0" setuptools wheel

# Option 1: pip (recommended)
pip wheel . --no-deps -w dist/

# Option 2: PEP 517 build frontend (also produces the sdist)
pip install build
python -m build            # writes dist/autograd-0.0.1-*.whl and dist/autograd-0.0.1.tar.gz
```

The result is `dist/autograd-0.0.1-cp311-cp311-linux_x86_64.whl` (the tags depend on your
Python version and platform). The wheel contains the compiled `pyautograd` extension.

Cython regenerates `src/pyautograd.cpp` from `src/pyautograd.pyx` as part of the build, so
edit the `.pyx`, never the generated `.cpp`.

## 3. Install the wheel

```bash
# into the current environment
pip install dist/autograd-0.0.1-cp311-cp311-linux_x86_64.whl numpy

# re-install after rebuilding
pip install --force-reinstall dist/autograd-0.0.1-cp311-cp311-linux_x86_64.whl

# verify
python -c "import pyautograd; print(pyautograd.__file__)"
```

Uninstall with `pip uninstall AUTOGRAD`. (The distribution name is `AUTOGRAD`, the
importable module is `pyautograd`.)

## 4. Compile and run the C++ modules on their own

The C++ library does not need Python or Cython. The demo `main()` lives in `autograd.cpp`;
the other files are linked alongside it.

```bash
g++ -std=c++17 -O3 -fopenmp -Isrc \
    src/autograd.cpp src/tensor.cpp src/context.cpp src/optimizer.cpp \
    -o autograd_demo

./autograd_demo
```

By default `main()` calls `test_train()`, which trains a small network with Adam for 100
epochs and prints `Loss at epoch=N : <loss>`. To run the finite-difference gradient check
instead, change `test_train();` to `test_network();` in `main()` (at the bottom of
`src/autograd.cpp`) and recompile. It prints the analytic gradients (from backpropagation)
followed by finite-difference estimates for comparison.

Useful variants:

```bash
# Debug build with assertions enabled (they are disabled under -DNDEBUG)
g++ -std=c++17 -O0 -g -fopenmp -Isrc src/autograd.cpp src/tensor.cpp src/context.cpp src/optimizer.cpp -o autograd_debug

# Memory checking with AddressSanitizer (+ LeakSanitizer on Linux)
g++ -std=c++17 -O1 -g -fsanitize=address -fno-omit-frame-pointer -fopenmp -Isrc \
    src/autograd.cpp src/tensor.cpp src/context.cpp src/optimizer.cpp -o autograd_asan
./autograd_asan
```

> Do **not** compile `src/autograd.cpp` together with `src/pyautograd.cpp`: the Cython
> module textually `#include`s `autograd.cpp`, so doing both duplicates symbols.
> `setup.py` already excludes `autograd.cpp` and `pyautograd.cpp` from the extension's
> extra sources for the same reason.

## 5. Checking for memory errors in the Python extension

Build the extension with AddressSanitizer in a scratch copy of this directory, then run
the example with the ASan runtime preloaded:

```bash
CFLAGS="-fsanitize=address -g -O1 -fno-omit-frame-pointer" \
LDFLAGS="-fsanitize=address" \
python setup.py build_ext --inplace

ASAN_OPTIONS=detect_leaks=1 \
LD_PRELOAD=$(gcc -print-file-name=libasan.so) \
python test_autograd.py
```

The CPython interpreter itself reports many harmless "leaks" at exit; look for stack
frames in `src/` to find real ones. Set `ASAN_OPTIONS=detect_leaks=0` to see only
memory errors such as double frees and use-after-free.

## 6. Regenerating the Cython output

`src/pyautograd.cpp` is produced from the `.pyx`. To regenerate it without building:

```bash
cython --cplus -3 src/pyautograd.pyx
```

## 7. Bazel

`BUILD.bazel` only exposes `setup.py` as a `py_library` with the Cython / numpy /
setuptools dependencies; the extension itself is built with the `setup.py` flow above.
Per the monorepo rules, do not edit generated sections of BUILD files by hand; use
`gazelle` for BUILD updates.

## Troubleshooting

| Symptom | Likely cause / fix |
|---------|--------------------|
| `ImportError: No module named pyautograd` | Run `python setup.py build_ext --inplace` first, or install the wheel; run Python from the directory containing the `.so`. |
| `fatal error: omp.h: No such file or directory` | Install the OpenMP development package for your compiler (e.g. `libgomp`/`libomp-dev`). |
| `numpy/arrayobject.h` not found | Install numpy in the same environment before building (`setup.py` adds `numpy.get_include()`). |
| `double free or corruption` / segfault | Tensor ownership mismatch between Python and C++; rebuild with ASan (section 5) to locate it. |
| Wheel tag mismatch on install | The wheel is built for one Python version (`cp311`); rebuild it with the interpreter you want to use. |
