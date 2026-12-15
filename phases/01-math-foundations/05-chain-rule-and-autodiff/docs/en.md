# Chain Rule & Automatic Differentiation

> The chain rule is the engine behind every neural network that learns.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 1, Lesson 04 (Derivatives & Gradients)
**Time:** ~90 minutes

> **Interactive walkthrough:** [XOR training walkthrough](xor-training-walkthrough.html). Open it in a browser to step through one training step of `demo_mlp_training` (forward, loss, backward, update) and scrub through all 100 steps, with the real numbers from `random.seed(42)`.

## Learning Objectives

- Build a minimal autograd engine (Value class) that records operations and computes gradients via reverse-mode autodiff
- Implement forward and backward passes through a computation graph using topological sort
- Construct and train a multi-layer perceptron on XOR using only the from-scratch autograd engine
- Verify autodiff correctness using gradient checking against numerical finite differences

## The Problem

You can compute derivatives of simple functions. But a neural network is not a simple function. It is hundreds of functions composed together: matrix multiply, add bias, apply activation, matrix multiply again, softmax, cross-entropy loss. The output is a function of a function of a function.

To train the network, you need the gradient of the loss with respect to every single weight. Doing this by hand is impossible for millions of parameters. Doing it numerically (finite differences) is too slow.

The chain rule gives you the math. Automatic differentiation gives you the algorithm. Together they let you compute exact gradients through arbitrary compositions of functions in time proportional to a single forward pass.

This is how PyTorch, TensorFlow, and JAX work. You will build a miniature version from scratch.

## The Concept

### The Chain Rule

If `y = f(g(x))`, the derivative of `y` with respect to `x` is:

```
dy/dx = dy/dg * dg/dx = f'(g(x)) * g'(x)
```

Multiply the derivatives along the chain. Each link contributes its local derivative.

Example: `y = sin(x^2)`

```
g(x) = x^2       g'(x) = 2x
f(g) = sin(g)     f'(g) = cos(g)

dy/dx = cos(x^2) * 2x
```

For deeper compositions, the chain extends:

```
y = f(g(h(x)))

dy/dx = f'(g(h(x))) * g'(h(x)) * h'(x)
```

Every layer in a neural network is one link in this chain.

### Computational Graphs

A computational graph makes the chain rule visual. Every operation becomes a node. Data flows forward through the graph. Gradients flow backward.

**Forward pass (compute values):**

```mermaid
graph TD
    x1["x1 = 2"] --> mul["* (multiply)"]
    x2["x2 = 3"] --> mul
    mul -->|"a = 6"| add["+ (add)"]
    b["b = 1"] --> add
    add -->|"c = 7"| relu["relu"]
    relu -->|"y = 7"| y["output y"]
```

**Backward pass (compute gradients):**

```mermaid
graph TD
    dy["dy/dy = 1"] -->|"relu'(c)=1 since c>0"| dc["dy/dc = 1"]
    dc -->|"dc/da = 1"| da["dy/da = 1"]
    dc -->|"dc/db = 1"| db["dy/db = 1"]
    da -->|"da/dx1 = x2 = 3"| dx1["dy/dx1 = 3"]
    da -->|"da/dx2 = x1 = 2"| dx2["dy/dx2 = 2"]
```

The backward pass applies the chain rule at every node, propagating gradients from output to inputs.

### Forward Mode vs Reverse Mode

There are two ways to apply the chain rule through a graph.

**Forward mode** starts at the inputs and pushes derivatives forward. It computes `dx/dx = 1` and propagates through each operation. Good when you have few inputs and many outputs.

```
Forward mode: seed dx/dx = 1, propagate forward

  x = 2       (dx/dx = 1)
  a = x^2     (da/dx = 2x = 4)
  y = sin(a)  (dy/dx = cos(a) * da/dx = cos(4) * 4 = -2.615)
```

**Reverse mode** starts at the output and pulls gradients backward. It computes `dy/dy = 1` and propagates through each operation in reverse. Good when you have many inputs and few outputs.

```
Reverse mode: seed dy/dy = 1, propagate backward

  y = sin(a)  (dy/dy = 1)
  a = x^2     (dy/da = cos(a) = cos(4) = -0.654)
  x = 2       (dy/dx = dy/da * da/dx = -0.654 * 4 = -2.615)
```

Neural networks have millions of inputs (weights) and one output (loss). Reverse mode computes all gradients in one backward pass. This is why backpropagation uses reverse mode.

| Mode | Seed | Direction | Best when |
|------|------|-----------|-----------|
| Forward | `dx_i/dx_i = 1` | Input to output | Few inputs, many outputs |
| Reverse | `dy/dy = 1` | Output to input | Many inputs, few outputs (neural nets) |

### Dual Numbers for Forward Mode

Forward mode can be implemented elegantly with dual numbers. A dual number has the form `a + b*epsilon` where `epsilon^2 = 0`.

```
Dual number: (value, derivative)

(2, 1) means: value is 2, derivative w.r.t. x is 1

Arithmetic rules:
  (a, a') + (b, b') = (a+b, a'+b')
  (a, a') * (b, b') = (a*b, a'*b + a*b')
  sin(a, a')         = (sin(a), cos(a)*a')
```

Seed the input variable with derivative 1. The derivative propagates automatically through every operation.

### Building an Autograd Engine

An autograd engine needs three things:

1. **Value wrapping.** Wrap every number in an object that stores its value and gradient.
2. **Graph recording.** Every operation records its inputs and the local gradient function.
3. **Backward pass.** Topological sort the graph, then walk it in reverse, applying the chain rule at each node.

This is exactly what PyTorch's `autograd` does. The `torch.Tensor` class wraps values, records operations when `requires_grad=True`, and computes gradients when you call `.backward()`.

### How PyTorch Autograd Works Under the Hood

When you write PyTorch code:

```python
x = torch.tensor(2.0, requires_grad=True)
y = x ** 2 + 3 * x + 1
y.backward()
print(x.grad)  # 7.0 = 2*x + 3 = 2*2 + 3
```

PyTorch internally:

1. Creates a `Tensor` node for `x` with `requires_grad=True`
2. Every operation (`**`, `*`, `+`) creates a new node and records the backward function
3. `y.backward()` triggers reverse-mode autodiff through the recorded graph
4. Each node's `grad_fn` computes local gradients and passes them to parent nodes
5. Gradients accumulate in `.grad` attributes via addition (not replacement)

The graph is dynamic (define-by-run). A new graph is built on every forward pass. This is why PyTorch supports control flow (if/else, loops) inside models.

```figure
chain-rule
```

## Build It

### Step 1: The Value class

```python
class Value:
    def __init__(self, data, children=(), op=''):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(children)
        self._op = op

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"
```

Every `Value` stores its numeric data, its gradient (initially zero), a backward function, and pointers to child nodes that produced it.

### Step 2: Arithmetic operations with gradient tracking

```python
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = Value(max(0, self.data), (self,), 'relu')
        def _backward():
            self.grad += (1.0 if out.data > 0 else 0.0) * out.grad
        out._backward = _backward
        return out
```

Each operation creates a closure that knows how to compute local gradients and multiply by the upstream gradient (`out.grad`). The `+=` handles the case where a value is used in multiple operations.

#### Own notes

How is the backward function built for a `Value`? I understand it calculates the gradient backwards, but what operation is applied on each node?

● There are two pieces with similar names:

- **`_backward`** (one per node, a closure): the **local** step. It pushes the gradient from one node to its direct inputs.
- **`backward()`** (called once on the final output): the **orchestrator**. It runs every node's `_backward` in the right order (see the notes after Step 3).

**The operation every node applies**

Each node uses the same rule, which is the chain rule:

```text
input.grad += (∂out/∂input) * out.grad
               └ local ┘       └ already known: ∂L/∂out ┘
```

`out.grad` holds ∂L/∂out, which is how much the final result L changes when this node changes. To get ∂L/∂input, multiply it by the **local derivative** of this one operation. The local derivative is simple calculus about a single op and doesn't depend on the rest of the graph. Each operation only has to know its own:

| Op (`out = ...`) | Local derivative | Line in `_backward` |
|---|---|---|
| `a + b` | ∂out/∂a = 1, ∂out/∂b = 1 | `self.grad += out.grad` |
| `a * b` | ∂out/∂a = b, ∂out/∂b = a | `self.grad += other.data * out.grad` |
| `a ** n` | n·aⁿ⁻¹ | `self.grad += n * (self.data ** (n - 1)) * out.grad` |
| `relu(a)` | 1 if a > 0 else 0 | `self.grad += (1.0 if out.data > 0 else 0.0) * out.grad` |
| `tanh(a)` | 1 − tanh²(a) | `self.grad += (1 - t ** 2) * out.grad` (reuses the saved `t`) |
| `exp(a)` | eᵃ | `self.grad += e * out.grad` |
| `log(a)` | 1/a | `self.grad += (1.0 / self.data) * out.grad` |

So `_backward` is always: for each input, `grad += local_derivative * out.grad`.

**Why it's a closure**

When `__mul__` runs, `_backward` captures `self`, `other` and `out`. The function is stored on `out` but not called yet. Later, when `backward()` calls `out._backward()`, the function can still reach those inputs and read `out.grad`, which has been filled in by then. Each node carries a small "how to send my gradient to my parents" function. Leaf nodes like `Value(2.0)` keep the default `lambda: None`, because they have no inputs to pass anything to.

**Why `+=` and not `=`**

A value can feed into more than one place. The multivariable chain rule says you **sum** the contributions from every path. The simplest example is `y = x * x`:

- `self` and `other` are both `x`
- `self.grad += x * 1` and `other.grad += x * 1` add up to `x.grad = 2x` ✓

With `=`, the second assignment would overwrite the first and you'd get `x` instead of `2x`. This is also why the training loop resets `p.grad = 0.0` before each `loss.backward()`. Without the reset, gradients from the previous step would keep adding up.

**Worked trace: `y = relu(x1 * x2 + 1)` with x1 = 2, x2 = 3**

Forward: `a = x1*x2 = 6` → `b = a + 1 = 7` → `y = relu(b) = 7`

| Step | Node's `_backward` | Result |
|---|---|---|
| seed | | `y.grad = 1` |
| relu | `b.grad += (7 > 0 ? 1 : 0) * 1` | `b.grad = 1` |
| `+` | `a.grad += 1 * 1`, `const.grad += 1 * 1` | `a.grad = 1` |
| `*` | `x1.grad += x2.data * a.grad = 3*1`<br>`x2.grad += x1.data * a.grad = 2*1` | `x1.grad = 3`, `x2.grad = 2` ✓ |

Each step only does local multiply-and-add. When these chain together, you get the full derivative.

**In short:** every node does "my gradient × my local derivative, added into each input". `backward()` makes sure the nodes run from output to inputs, so each node's gradient is complete before it gets passed on.

### Step 3: The backward pass

```python
    def backward(self):
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)

        self.grad = 1.0
        for v in reversed(topo):
            v._backward()
```

Topological sort ensures every node's gradient is fully computed before it propagates to its children. The seed gradient is 1.0 (dy/dy = 1).

#### Own notes

What is a topological sort?

● A **topological sort** puts the nodes of a directed graph in a line so that **every node comes after all the nodes it depends on**. It only works when the graph has no cycles. Computation graphs never do, because a value can't depend on itself.

An everyday example is getting dressed. Socks come before shoes, and underwear before pants. A topological sort is any order that respects all of those rules. Several orders can be valid. Socks → underwear → pants → shoes works, and so does underwear → socks → pants → shoes.

**In the computation graph**

The edges are "is an input to". For `y = relu(x1 * x2 + 1)`:

```mermaid
graph LR
  x1 --> a["a = x1*x2"]
  x2 --> a
  a --> b["b = a + 1"]
  c1["1"] --> b
  b --> y["y = relu(b)"]
```

One valid topological order is `[x1, x2, a, 1, b, y]`. Each node comes after the values it was computed from.

**How `build_topo` produces it**

It's a depth-first search that appends a node **after** all its inputs have been appended (a post-order traversal). So no node can appear before its inputs. The `visited` set makes sure a node shared by several paths is added only once.

Trace from `y`: visit y → visit b → visit a → x1 has no inputs, append it → append x2 → append a → append `1` → append b → append y.

**Why `backward()` reverses it**

Forward computation needs inputs before outputs, which is the topological order. Backward needs the opposite: a node may only pass its gradient back once **every node that uses it** has already added to its `.grad`. Reversing the list gives that: `y, b, 1, a, x2, x1`.

Here is where the order really matters. Take a node that is used twice:

```python
a = x * x
b = a + 1
y = a * b      # a reaches y directly AND through b
```

`a.grad` gets two contributions: one straight from `y`, and one coming back through `b`. If `a._backward()` ran after only the first one, it would send an incomplete gradient on to `x`, and `x.grad` would be wrong. In topological order, `b` comes after `a` because `b` depends on `a`. In reverse, `b` runs **before** `a`. So by the time `a` passes its gradient back, `a.grad` already holds both contributions.

**In short:** the topological sort lists the graph as "inputs before the things built from them". Walking it backwards guarantees each node's gradient is complete before it gets passed on.

### Step 4: More operations for a complete engine

The basic Value class handles addition, multiplication, and relu. A real autograd engine needs more. Here are the operations you need to build neural networks:

```python
    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return other + (-self)

    def __pow__(self, n):
        out = Value(self.data ** n, (self,), f'**{n}')
        def _backward():
            self.grad += n * (self.data ** (n - 1)) * out.grad
        out._backward = _backward
        return out

    def __truediv__(self, other):
        return self * (other ** -1) if isinstance(other, Value) else self * (Value(other) ** -1)

    def exp(self):
        import math
        e = math.exp(self.data)
        out = Value(e, (self,), 'exp')
        def _backward():
            self.grad += e * out.grad
        out._backward = _backward
        return out

    def log(self):
        import math
        out = Value(math.log(self.data), (self,), 'log')
        def _backward():
            self.grad += (1.0 / self.data) * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        import math
        t = math.tanh(self.data)
        out = Value(t, (self,), 'tanh')
        def _backward():
            self.grad += (1 - t ** 2) * out.grad
        out._backward = _backward
        return out
```

**Why each operation matters:**

| Operation | Backward rule | Used in |
|-----------|--------------|---------|
| `__sub__` | Reuses add + neg | Loss computation (pred - target) |
| `__pow__` | n * x^(n-1) | Polynomial activations, MSE (error^2) |
| `__truediv__` | Reuses mul + pow(-1) | Normalization, learning rate scaling |
| `exp` | exp(x) * upstream | Softmax, log-likelihood |
| `log` | (1/x) * upstream | Cross-entropy loss, log probabilities |
| `tanh` | (1 - tanh^2) * upstream | Classic activation function |

The clever part: `__sub__` and `__truediv__` are defined in terms of existing operations. They get correct gradients for free because the chain rule composes through the underlying add/mul/pow operations.

### Step 5: Mini MLP from scratch

With a complete Value class, you can build a neural network. No PyTorch. No NumPy. Just Values and the chain rule.

```python
import random

class Neuron:
    def __init__(self, n_inputs):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(n_inputs)]
        self.b = Value(0.0)

    def __call__(self, x):
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh()

    def parameters(self):
        return self.w + [self.b]

class Layer:
    def __init__(self, n_inputs, n_outputs):
        self.neurons = [Neuron(n_inputs) for _ in range(n_outputs)]

    def __call__(self, x):
        return [n(x) for n in self.neurons]

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]

class MLP:
    def __init__(self, sizes):
        self.layers = [Layer(sizes[i], sizes[i+1]) for i in range(len(sizes)-1)]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x[0] if len(x) == 1 else x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
```

A `Neuron` computes `tanh(w1*x1 + w2*x2 + ... + b)`. A `Layer` is a list of neurons. An `MLP` stacks layers. Every weight is a `Value`, so calling `loss.backward()` propagates gradients to every parameter.

#### Own notes

What is a neuron, and how is it different from a weight? And a parameter?

● For `MLP([2, 4, 1])`:

- **Neuron**: a small computation that doesn't store a value of its own. It multiplies each input by a weight, adds a bias, and applies tanh. That's the `Neuron` class, and this network has **5** of them: 4 hidden and 1 output. The two inputs `x1` and `x2` aren't neurons because they're just values passed in.
- **Weight**: one number on one connection, saying how strongly one value pushes one neuron. Each neuron owns one weight per input (`self.w`). The network has 2×4 + 4×1 = **12 weights**.
- **Bias**: each neuron also owns one bias (`self.b`), an offset added to its sum. That's **5 biases**.
- **Parameter**: every number that training is allowed to change, so all weights plus all biases: **12 + 5 = 17**. These are what `model.parameters()` returns and what `p.data -= lr * p.grad` updates. Inputs, targets and the learning rate (`lr`) are not parameters.

So a neuron *owns* parameters: one weight per input plus one bias.

Where do the weights come from? E.g. the inputs have weights going into the hidden layer.

● They start out as **random numbers**, and training then adjusts them.

1. **Created in `Neuron.__init__`.** When a neuron is built, it draws one random weight between −1 and 1 **for each input it will receive** (`random.uniform(-1, 1)`), and sets its bias to 0. The weights belong to the neuron the line points *into*. So the lines x1→h1 and x2→h1 are the two entries of `h1.w`. The input x1 doesn't own anything.

   `MLP([2, 4, 1])` builds neurons in this order, and each one calls `random.uniform` once per input:

   | Neuron | `n_inputs` | Weights drawn (`self.w`) |
   |---|---|---|
   | h1 | 2 | [+0.2789, −0.9500] |
   | h2 | 2 | [−0.4499, −0.5536] |
   | h3 | 2 | [+0.4729, +0.3534] |
   | h4 | 2 | [+0.7844, −0.8261] |
   | out | 4 | [−0.1562, −0.9404, −0.5627, +0.0107] |

2. **Always the same because of `random.seed(42)`.** A seed makes the random generator produce the same sequence every run, so the demo is reproducible. Change the seed and you get different starting weights and a different training path. With an unlucky seed, 100 steps might not be enough to solve XOR.

3. **Changed by the update step.** After that, nothing assigns weights directly again. Every training step nudges each one against its gradient: `p.data -= lr * p.grad`.

Why random, and not all zeros? If every weight started at the same value, all four hidden neurons would compute the same output. They'd get the same gradient and receive the same update, so they would stay identical forever: one neuron copied four times. Random starting values make each neuron different from the beginning (*symmetry breaking*), so each one can learn a different feature. Because the weights already differ, the biases can safely start at 0.

The range −1 to 1 keeps the starting sums small. With large sums, tanh would flatten out (saturate) and its gradient, 1 − tanh², would be close to 0, which makes learning slow. Real libraries scale this range based on how many inputs a neuron has (Xavier/He initialization). This demo just uses a fixed range.

Why is `return act.tanh()` the return value of a neuron call?

● A neuron works in two steps:

1. **Linear part:** `act = w1*x1 + w2*x2 + ... + b`. Because `sum` gets `self.b` as its starting value, the bias is included without a separate addition.
2. **Nonlinearity (activation):** `tanh(act)`.

The return value is the neuron's output, called its **activation**. That output becomes an input to the next layer.

Why apply a nonlinearity at all? If the neuron returned plain `act`, every layer would only compute a weighted sum plus a constant. Stacking such layers doesn't help, because a linear function of a linear function is still linear:

```text
W2 (W1 x + b1) + b2  =  (W2 W1) x + (W2 b1 + b2)  =  W' x + b'
```

The `[2, 4, 1]` network would collapse into a single linear neuron. **XOR can't be solved by a linear function**: no single straight line separates `(0,1),(1,0)` from `(0,0),(1,1)`. A nonlinearity between layers is what lets depth build curved decision boundaries.

Why tanh specifically? Other activations, like `relu`, would work too. tanh suits this demo because:

- **Output range is (−1, 1).** The XOR targets are `-1.0` and `1.0`, so the final neuron's output naturally lands in the target range.
- **Smooth, with a cheap derivative.** 1 − tanh², which `_backward` computes from the saved `t`.
- **Zero-centered.** Outputs can be positive or negative, which tends to make gradient descent behave better than activations that are only positive.

`act.tanh()` returns a `Value`, not a float. The tanh node joins the computation graph, along with every `wi * xi` and `+` inside the sum. When you call `loss.backward()`, the gradient flows back through this tanh node into each weight and bias.

Why are the sizes `i` and `i + 1` for the input and output of a layer in `MLP.__init__`?

● `sizes` lists the width of each stage of the network, starting with the input. For `MLP([2, 4, 1])`: 2 input values (not neurons, just the x's), 4 hidden neurons, 1 output neuron.

A layer is the connection **between two consecutive stages**. Its number of inputs is the width of the stage before it, `sizes[i]`. Its number of outputs is the width of the stage after it, `sizes[i + 1]`:

| `i` | `Layer(sizes[i], sizes[i+1])` | Meaning |
|---|---|---|
| 0 | `Layer(2, 4)` | 2 inputs feed 4 hidden neurons |
| 1 | `Layer(4, 1)` | 4 hidden outputs feed 1 output neuron |

`range(len(sizes) - 1)` gives `0, 1`. With 3 stages there are only 2 gaps between them, so there are 2 layers.

```mermaid
graph LR
  S0["stage 0<br/>2 values"] -- "Layer(2, 4)" --> S1["stage 1<br/>4 values"]
  S1 -- "Layer(4, 1)" --> S2["stage 2<br/>1 value"]
```

The sizes have to chain like this because the output of one layer is the input to the next (`x = layer(x)` in `MLP.__call__`). `Layer(2, 4)` returns a list of **4** Values, and `Layer(4, 1)` is built from `Neuron(4)`, so each neuron has **4** weights and expects 4 inputs. Taking both from the shared entry `sizes[i + 1]` guarantees they match. If you wrote the layers by hand as `Layer(2, 4)` and `Layer(3, 1)`, the `zip(self.w, x)` in `Neuron.__call__` would silently drop the 4th input instead of raising an error.

Parameter count: `Layer(2, 4)` has 4 neurons × (2 weights + 1 bias) = 12, and `Layer(4, 1)` has 1 × (4 + 1) = 5, for the 17 parameters above.

**Training on XOR:**

```python
random.seed(42)
model = MLP([2, 4, 1])  # 2 inputs, 4 hidden neurons, 1 output

xs = [[0, 0], [0, 1], [1, 0], [1, 1]]
ys = [-1, 1, 1, -1]  # XOR pattern (using -1/1 for tanh)

for step in range(100):
    preds = [model(x) for x in xs]
    loss = sum((p - y) ** 2 for p, y in zip(preds, ys))

    for p in model.parameters():
        p.grad = 0.0
    loss.backward()

    lr = 0.05
    for p in model.parameters():
        p.data -= lr * p.grad

    if step % 20 == 0:
        print(f"step {step:3d}  loss = {loss.data:.4f}")

print("\nPredictions after training:")
for x, y in zip(xs, ys):
    print(f"  input={x}  target={y:2d}  pred={model(x).data:6.3f}")
```

This is micrograd. A complete neural network training loop in pure Python with automatic differentiation. Every commercial deep learning framework does the same thing at massive scale.

#### Own notes

See the [XOR training walkthrough](xor-training-walkthrough.html) for this loop step by step, with the real numbers.

What are `xs` and `ys`?

● They're the training data: the four rows of the XOR truth table.

| `xs[k]` (input) | XOR | `ys[k]` (target) |
|---|---|---|
| (0, 0) | false | −1 |
| (0, 1) | true | +1 |
| (1, 0) | true | +1 |
| (1, 1) | false | −1 |

- **`xs`** holds the inputs. Each one is a list of two values, because the network has 2 inputs. In `code/autodiff.py` they're wrapped in `Value` so they can go into the computation graph. They aren't parameters and never get updated.
- **`ys`** holds the target answers, as plain numbers.

XOR is normally written with 0/1. Here "false" is **−1** and "true" is **+1**. The output neuron ends in tanh, which can only produce values between −1 and +1, so targets of ±1 fit its range. A target of 0 would sit in the middle of that range, and the network would have to output exactly 0 to be "right" about false.

What is the loss function in human-readable form? Is there any significance in the function chosen?

● `code/autodiff.py` writes it as `(p + Value(-y)) ** 2`, which is the same as `(p - y) ** 2` above. In math:

```text
loss = Σₖ (predictionₖ − targetₖ)²
```

In words: **for each of the 4 examples, take how far the prediction is from the target, square it, and add the four results.** This is the *sum of squared errors* (SSE). At step 0 the predictions are `[0.000, 0.372, 0.113, 0.403]`:

```text
(0.000 − (−1))² = 1.000
(0.372 −   1 )² = 0.395
(0.113 −   1 )² = 0.787
(0.403 − (−1))² = 1.967
                  ─────
          loss  ≈ 4.149
```

A loss of 0 would mean every prediction hits its target exactly.

Why this function? Squared error is the simplest reasonable choice here:

- **Squaring makes every error positive.** Without it, an error of +0.5 on one example and −0.5 on another would cancel out to 0 and look perfect.
- **Big errors cost more.** An error of 2 costs 4, but an error of 0.5 costs only 0.25. Training focuses on the examples that are furthest off. Above, (1, 1) has the largest share.
- **The derivative is simple and smooth.** ∂/∂p (p − y)² = 2(p − y). The gradient points straight toward the target, and it shrinks as you get closer, so the steps get smaller near the answer. Absolute error |p − y| has no derivative at 0, and its gradient stays the same size no matter how close you are.
- **Sum vs mean.** Dividing by 4 would give the *mean squared error* (MSE), the version you'll see most often. That only scales every gradient by ¼, which has the same effect as using a smaller learning rate.

Limitations:

- Because tanh can never actually reach ±1, the loss never reaches exactly 0. It just keeps getting smaller.
- The gradient passes through tanh's (1 − p²). As predictions approach ±1, that factor goes to 0, so learning slows near the end. You can see this in the loss curve flattening.
- For classification tasks, real code usually uses **cross-entropy** (with sigmoid or softmax outputs) instead. Its gradients don't fade like this, and it has a cleaner probability interpretation. Squared error is the natural choice when you're predicting a number (regression). It also follows from assuming Gaussian noise on the targets. For a 4-example teaching demo, squared error keeps the math easy to follow.

### Step 6: Gradient checking

How do you know your autodiff is correct? Compare it against numerical derivatives. This is gradient checking.

```python
def gradient_check(build_expr, x_val, h=1e-7):
    x = Value(x_val)
    y = build_expr(x)
    y.backward()
    autodiff_grad = x.grad

    y_plus = build_expr(Value(x_val + h)).data
    y_minus = build_expr(Value(x_val - h)).data
    numerical_grad = (y_plus - y_minus) / (2 * h)

    diff = abs(autodiff_grad - numerical_grad)
    return autodiff_grad, numerical_grad, diff
```

Test it on a complex expression:

```python
def expr(x):
    return (x ** 3 + x * 2 + 1).tanh()

ad, num, diff = gradient_check(expr, 0.5)
print(f"Autodiff:  {ad:.8f}")
print(f"Numerical: {num:.8f}")
print(f"Difference: {diff:.2e}")
# Difference should be < 1e-5
```

Gradient checking is essential when implementing new operations. If your backward pass has a bug, the numerical check catches it. Every serious deep learning implementation runs gradient checks during development.

**When to use gradient checking:**

| Situation | Do gradient check? |
|-----------|-------------------|
| Adding a new operation to your autograd | Yes, always |
| Debugging a training loop that won't converge | Yes, check gradients first |
| Production training | No, too slow (2x forward passes per parameter) |
| Unit tests for autograd code | Yes, automate it |

### Step 7: Verify against manual calculation

```python
x1 = Value(2.0)
x2 = Value(3.0)
a = x1 * x2          # a = 6.0
b = a + Value(1.0)    # b = 7.0
y = b.relu()          # y = 7.0

y.backward()

print(f"y = {y.data}")          # 7.0
print(f"dy/dx1 = {x1.grad}")   # 3.0 (= x2)
print(f"dy/dx2 = {x2.grad}")   # 2.0 (= x1)
```

Manual check: `y = relu(x1*x2 + 1)`. Since `x1*x2 + 1 = 7 > 0`, relu is identity.
`dy/dx1 = x2 = 3`. `dy/dx2 = x1 = 2`. The engine matches.

## Use It

### Verify against PyTorch

```python
import torch

x1 = torch.tensor(2.0, requires_grad=True)
x2 = torch.tensor(3.0, requires_grad=True)
a = x1 * x2
b = a + 1.0
y = torch.relu(b)
y.backward()

print(f"PyTorch dy/dx1 = {x1.grad.item()}")  # 3.0
print(f"PyTorch dy/dx2 = {x2.grad.item()}")  # 2.0
```

Same gradients. Your engine computes the same result as PyTorch because the math is the same: reverse-mode autodiff via the chain rule.

### A more complex expression

```python
a = Value(2.0)
b = Value(-3.0)
c = Value(10.0)
f = (a * b + c).relu()  # relu(2*(-3) + 10) = relu(4) = 4

f.backward()
print(f"df/da = {a.grad}")  # -3.0 (= b)
print(f"df/db = {b.grad}")  #  2.0 (= a)
print(f"df/dc = {c.grad}")  #  1.0
```

## Ship It

This lesson produces:
- `outputs/skill-autodiff.md` -- a skill for building and debugging autograd systems
- `code/autodiff.py` -- a minimal autograd engine you can extend

The Value class built here is the foundation for the neural network training loop in Phase 3.

## Exercises

1. Add `__pow__` to the Value class so you can compute `x ** n`. Verify that `d/dx(x^3)` at `x=2` equals `12.0`.

2. Add `tanh` as an activation function. Verify that `tanh'(0) = 1` and `tanh'(2) = 0.0707` (approx).

3. Build a computation graph for a single neuron: `y = relu(w1*x1 + w2*x2 + b)`. Compute all five gradients and verify against PyTorch.

4. Implement forward-mode autodiff using dual numbers. Create a `Dual` class and verify it gives the same derivatives as your reverse-mode engine.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Chain rule | "Multiply the derivatives" | The derivative of composed functions equals the product of each function's local derivative, evaluated at the right point |
| Computational graph | "The network diagram" | A directed acyclic graph where nodes are operations and edges carry values (forward) or gradients (backward) |
| Forward mode | "Push derivatives forward" | Autodiff that propagates derivatives from inputs to outputs. One pass per input variable. |
| Reverse mode | "Backpropagation" | Autodiff that propagates gradients from outputs to inputs. One pass per output variable. |
| Autograd | "Automatic gradients" | A system that records operations on values, builds a graph, and computes exact gradients via the chain rule |
| Dual numbers | "Value plus derivative" | Numbers of the form a + b*epsilon (epsilon^2 = 0) that carry derivative information through arithmetic |
| Topological sort | "Dependency order" | Ordering graph nodes so every node comes after all its dependencies. Required for correct gradient propagation. |
| Gradient accumulation | "Add, don't replace" | When a value feeds into multiple operations, its gradient is the sum of all incoming gradient contributions |
| Dynamic graph | "Define by run" | A computation graph rebuilt on every forward pass, allowing Python control flow inside models (PyTorch style) |
| Gradient checking | "Numerical verification" | Comparing autodiff gradients against numerical finite-difference gradients to verify correctness. Essential for debugging. |
| MLP | "Multi-layer perceptron" | A neural network with one or more hidden layers of neurons. Each neuron computes a weighted sum plus bias, then applies an activation function. |
| Neuron | "Weighted sum + activation" | The basic unit: output = activation(w1*x1 + w2*x2 + ... + b). The weights and bias are learnable parameters. |

## Further Reading

- [3Blue1Brown: Backpropagation calculus](https://www.youtube.com/watch?v=tIeHLnjs5U8) -- visual explanation of the chain rule in neural networks
- [PyTorch Autograd mechanics](https://pytorch.org/docs/stable/notes/autograd.html) -- how the real system works
- [Baydin et al., Automatic Differentiation in Machine Learning: a Survey](https://arxiv.org/abs/1502.05767) -- comprehensive reference
