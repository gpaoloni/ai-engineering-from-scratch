# Linear Algebra Intuition

> Every AI model is just matrix math wearing a fancy hat.

**Type:** Learn
**Languages:** Python, Julia
**Prerequisites:** Phase 0
**Time:** ~60 minutes

## Learning Objectives

- Implement vector and matrix operations (addition, dot product, matrix multiply) from scratch in Python
- Explain geometrically what the dot product, projection, and Gram-Schmidt process do
- Determine linear independence, rank, and basis of a set of vectors using row reduction
- Connect linear algebra concepts to their AI applications: embeddings, attention scores, and LoRA

## The Problem

Open any ML paper. Within the first page, you'll see vectors, matrices, dot products, and transformations. Without linear algebra intuition, these are just symbols. With it, you can see what a neural network is actually doing -- moving points around in space.

You don't need to be a mathematician. You need to see what these operations mean geometrically, then code them yourself.

## The Concept

### Vectors Are Points (and Directions)

A vector is just a list of numbers. But those numbers mean something -- they're coordinates in space.

**2D vector [3, 2]:**

| x   | y   | Point                                                      |
| --- | --- | ---------------------------------------------------------- |
| 3   | 2   | The vector points from origin (0,0) to (3, 2) on the plane |

The vector has magnitude sqrt(3^2 + 2^2) = sqrt(13) and points up and to the right.

In AI, vectors represent everything:

- A word → a vector of 768 numbers (its "meaning" in embedding space)
- An image → a vector of millions of pixel values
- A user → a vector of preferences

#### Own notes

Because of Pithagora's theorem, I get why |v| = sqrt(v1^2 + v2^2), where v = [v1, v2]. But why for more dimensions is still used the square root?

● Because it's still Pythagoras, just applied more than once. Each step uses a right triangle, and a right triangle always lies flat in a 2D plane, so the rule never changes from "square, add, square root."

3D: two steps

Take v = [x, y, z], like the corner-to-corner diagonal of a box.

Step 1, the floor diagonal. Ignore height. [x, y] is a normal 2D vector:

d = sqrt(x² + y²)

Step 2, go up. The floor diagonal d and the vertical edge z are perpendicular, since height is at a right angle to the floor. They form a new right triangle whose hypotenuse is v:

|v| = sqrt(d² + z²) = sqrt(x² + y² + z²)

The inner square root cancels against the square (d² = x² + y²), so you're left with a single one.

```mermaid
graph LR
  A["[x, y, z]"] --> B["Floor: d² = x² + y²"]
  B --> C["Up: |v|² = d² + z²"]
  C --> D["|v| = sqrt(x² + y² + z²)"]
```

Any number of dimensions

Repeat the same move. Each new axis is perpendicular to everything before it, so you get one more right triangle:

|v|² = v1² + v2² + v3² + ... + vn²
|v| = sqrt(v1² + v2² + ... + vn²)

So a 768-dimensional embedding is 767 of these steps chained together.

Why not a cube root in 3D?

The square root comes from the triangle, not from the number of dimensions. Pythagoras is a² + b² = c², and every step uses a 2D right triangle. The squares never become cubes.

Link to the dot product

This is also why the lesson's Vector.magnitude() works:

v · v = v1·v1 + v2·v2 + ... = |v|² → |v| = sqrt(v · v)

The Julia code in the lesson writes the norm as √(a ⋅ a) for the same reason. And in the projection formula, b·b is just |b|².

### Matrices Are Transformations

A matrix transforms one vector into another. It can rotate, scale, stretch, or project.

```mermaid
graph LR
    subgraph Before
        A["Point A"]
        B["Point B"]
    end
    subgraph Matrix["Matrix Multiplication"]
        M["M (transformation)"]
    end
    subgraph After
        A2["Point A'"]
        B2["Point B'"]
    end
    A --> M
    B --> M
    M --> A2
    M --> B2
```

In AI, matrices ARE the model:

- Neural network weights → matrices that transform input into output
- Attention scores → matrices that decide what to focus on
- Embeddings → matrices that map words to vectors

### The Dot Product Measures Similarity

The dot product of two vectors tells you how similar they are.

```
a · b = a₁×b₁ + a₂×b₂ + ... + aₙ×bₙ

Same direction:      a · b > 0  (similar)
Perpendicular:       a · b = 0  (unrelated)
Opposite direction:  a · b < 0  (dissimilar)
```

This is literally how search engines, recommendation systems, and RAG work -- find vectors with high dot products.

#### Own notes

The `Vector` class implements cosine similarity as `self.dot(other) / (self.magnitude() * other.magnitude())`. I have an intuition for why it works, but what's the math behind it? Is it because the vectors "point in the same direction (mostly)"?

● Yes. Cosine similarity measures how much two vectors point the same way and ignores how long they are. The formula works because it gives exactly the **cosine of the angle between them**.

**The key identity**

The dot product has two definitions that turn out to be equal:

```text
algebraic:  a·b = a₁b₁ + a₂b₂ + ... + aₙbₙ
geometric:  a·b = |a| |b| cos θ        (θ = angle between a and b)
```

Divide the geometric one by `|a| |b|`:

```text
cos θ = a·b / (|a| |b|)
```

That's the `cosine_similarity` code. The real question is why the two definitions are equal.

**Why the two definitions agree**

Put `a` and `b` tail to tail. The third side of the triangle is `a − b`. Its length can be found in two ways.

1. **The law of cosines** (Pythagoras extended to triangles without a right angle):

   ```text
   |a − b|² = |a|² + |b|² − 2|a||b| cos θ
   ```

2. **Algebra.** From the magnitude notes, `|v|² = v·v`, so:

   ```text
   |a − b|² = (a − b)·(a − b)
            = a·a − 2 a·b + b·b
            = |a|² + |b|² − 2 a·b
   ```

Both describe the same length, so the leftover terms must match:

```text
−2 |a||b| cos θ = −2 a·b   →   a·b = |a| |b| cos θ   ✓
```

Right angle check: when θ = 90°, cos θ = 0, so `a·b = 0`. That's the "perpendicular means dot product 0" rule above.

```mermaid
graph LR
    A["|a − b|²"] --> L["Law of cosines: |a|² + |b|² − 2|a||b| cos θ"]
    A --> D["Dot product: |a|² + |b|² − 2 a·b"]
    L --> EQ["a·b = |a||b| cos θ"]
    D --> EQ
    EQ --> C["cos θ = a·b / (|a||b|)"]
```

**The projection view**

In the projection section, the shadow of `a` on `b` has length `a·b / |b|`. Trigonometry also says the shadow has length `|a| cos θ`, since it's the adjacent side of a right triangle with hypotenuse `|a|`. Dividing the shadow by `|a|`:

```text
cos θ = (a·b / |b|) / |a|  =  what fraction of a's length falls along b
```

- 1 means all of `a` lies along `b` (same direction).
- 0 means none of it does (perpendicular).
- −1 means all of it lies along `b`, pointing the opposite way.

**Why divide by the magnitudes at all?**

A raw dot product mixes up two things: **direction** and **length**.

```text
a = [1, 2, 3]
b = [2, 4, 6]   (same direction as a, twice as long)
c = [3, 2, 1]   (different direction)

a·a = 14     a·b = 28     a·c = 10
cos(a, a) = 1     cos(a, b) = 1     cos(a, c) ≈ 0.71
```

By raw dot product, `b` looks more similar to `a` than `a` is to itself, just because `b` is longer. Dividing by `|a||b|` removes length, so only the angle is left. The result always falls between −1 and 1, whatever the dimension or scale.

An equivalent way to see it is to normalize first and then take the dot product:

```text
cos θ = (a / |a|) · (b / |b|)
```

**Why this matters for embeddings**

With embeddings, length often tracks things like word frequency or text length rather than meaning, so the direction is what carries the meaning. That's why RAG and similarity search use cosine similarity. Many vector databases store vectors already normalized to length 1. Then cosine similarity is just the dot product, which is cheaper to compute.

**Edge case:** cosine similarity is undefined for a zero vector, because you'd divide by 0. The lesson's `cosine_similarity` would raise `ZeroDivisionError` there.

### Linear Independence

Vectors are linearly independent if no vector in the set can be written as a combination of the others. If v1, v2, v3 are independent, they span a 3D space. If one is a combination of the others, they only span a plane.

Why it matters for AI: your feature matrix should have linearly independent columns. If two features are perfectly correlated (linearly dependent), the model cannot distinguish their effects. This causes multicollinearity in regression -- the weight matrix becomes unstable, and small input changes produce wild output swings.

**Concrete example:**

```
v1 = [1, 0, 0]
v2 = [0, 1, 0]
v3 = [2, 1, 0]   # v3 = 2*v1 + v2
```

v1 and v2 are independent -- neither is a scalar multiple or combination of the other. But v3 = 2*v1 + v2, so {v1, v2, v3} is a dependent set. These three vectors all lie in the xy-plane. No matter how you combine them, you cannot reach [0, 0, 1]. You have three vectors but only two dimensions of freedom.

In a dataset: if feature_3 = 2*feature_1 + feature_2, adding feature_3 gives the model zero new information. Worse, it makes the normal equations singular -- there is no unique solution for the weights.

### Basis and Rank

A basis is a minimal set of linearly independent vectors that span the entire space. The number of basis vectors is the dimension of the space.

The standard basis for 3D space is {[1,0,0], [0,1,0], [0,0,1]}. But any three independent vectors in 3D form a valid basis. The choice of basis is a choice of coordinate system.

Rank of a matrix = number of linearly independent columns = number of linearly independent rows. If rank < min(rows, cols), the matrix is rank-deficient. This means:

- The system has infinitely many solutions (or none)
- Information is lost in the transformation
- The matrix cannot be inverted

| Situation                                   | Rank             | What it means for ML                                                                                             |
| ------------------------------------------- | ---------------- | ---------------------------------------------------------------------------------------------------------------- |
| Full rank (rank = min(m, n))                | Maximum possible | Unique least-squares solution exists. Model is well-conditioned.                                                 |
| Rank deficient (rank < min(m, n))           | Below maximum    | Features are redundant. Infinitely many weight solutions. Regularization needed.                                 |
| Rank 1                                      | 1                | Every column is a scaled copy of one vector. All data lies on a line.                                            |
| Near rank-deficient (small singular values) | Numerically low  | Matrix is ill-conditioned. Tiny input noise causes large output changes. Use SVD truncation or ridge regression. |

### Projection

Projecting vector **a** onto vector **b** gives the component of **a** in the direction of **b**:

```
proj_b(a) = (a dot b / b dot b) * b
```

The residual (a - proj_b(a)) is perpendicular to b. This orthogonal decomposition is the foundation of least-squares fitting.

Projection is everywhere in ML:

- Linear regression minimizes the distance from observations to the column space -- the solution IS a projection
- PCA projects data onto the directions of maximum variance
- Attention in transformers computes projections of queries onto keys

```mermaid
graph LR
    subgraph Projection["Projection of a onto b"]
        direction TB
        O["Origin"] --> |"b (direction)"| B["b"]
        O --> |"a (original)"| A["a"]
        O --> |"proj_b(a)"| P["projection"]
        A -.-> |"residual (perpendicular)"| P
    end
```

**Example:** a = [3, 4], b = [1, 0]

proj_b(a) = (3*1 + 4*0) / (1*1 + 0*0) *[1, 0] = 3* [1, 0] = [3, 0]

The projection drops the y-component. This is dimensionality reduction in its simplest form -- throw away the directions you don't care about.

#### Own notes

Help me understand the projection section, with an example and a diagram. Is the formula for proj_b(a) correct?

● Yes, the formula is correct.

**What projection is**

`proj_b(a)` answers one question: **how much of `a` points in the direction of `b`?** Think of shining a light straight down onto the line through `b`. The projection is the shadow `a` casts on that line.

```text
proj_b(a) = (a·b / b·b) * b
```

There are two parts:

- **`b`** gives the direction, so the result always lies on the line through `b`.
- **`a·b / b·b`** is a single number that says how far along `b` to go. Dividing by `b·b` (which is |b|²) means the length of `b` doesn't matter. Scaling `b` by 10 gives the same shadow.

What's left over, `a − proj_b(a)`, is the **residual**. It is always perpendicular to `b`. So any vector splits cleanly into a part along `b` plus a part at a right angle to it.

**A worked example**

The lesson's example (`a = [3, 4]`, `b = [1, 0]`) projects onto the x-axis, so the answer `[3, 0]` looks obvious. A slanted `b` shows more of what's going on:

```text
a = [2, 3],  b = [4, 1]

a·b = 2·4 + 3·1 = 11
b·b = 4·4 + 1·1 = 17

proj_b(a) = 11/17 · [4, 1] ≈ [2.59, 0.65]
residual  = a − proj     ≈ [-0.59, 2.35]

check: residual · b = -0.59·4 + 2.35·1 ≈ 0  ✓ (perpendicular)
```

```mermaid
graph LR
    A["a = [2, 3]"] -->|"part along b: (a·b / b·b) b"| P["proj_b(a) ≈ [2.59, 0.65]"]
    A -->|"what's left: a − proj_b(a)"| R["residual ≈ [-0.59, 2.35]"]
    P --> CHK["proj + residual = a"]
    R --> CHK
    R -.->|"residual · b = 0"| B["b = [4, 1] (perpendicular)"]
```

**Two small problems in the lesson text**

1. **The Mermaid diagram's residual arrow points the wrong way.** It draws `A -.-> P` (from `a` to the projection). The residual `a − proj_b(a)` actually runs from the projection to `a`. Mermaid can't draw angles anyway, so it can't show the right angle, which is the main point.
2. **"Attention computes projections of queries onto keys" is loose.** Attention uses the raw dot product `q·k` (scaled by 1/√d). That's only the top half of the projection coefficient, with no division by `k·k`. It's closer to say attention measures how well each query lines up with each key.

**Why it matters for ML**

Linear regression does the same thing in more dimensions. It projects the target vector `y` onto the space spanned by the feature columns. The fitted values are the shadow, and the errors are the perpendicular residual. That's why least-squares errors are always uncorrelated with the features.

### Gram-Schmidt Process

Converting any set of independent vectors into an orthonormal basis. Orthonormal means every vector has length 1 and every pair is perpendicular.

The algorithm:

1. Take the first vector, normalize it
2. Take the second vector, subtract its projection onto the first, normalize
3. Take the third vector, subtract its projections onto all previous vectors, normalize
4. Repeat for remaining vectors

```
Input:  v1, v2, v3, ... (linearly independent)

u1 = v1 / |v1|

w2 = v2 - (v2 dot u1) * u1
u2 = w2 / |w2|

w3 = v3 - (v3 dot u1) * u1 - (v3 dot u2) * u2
u3 = w3 / |w3|

Output: u1, u2, u3, ... (orthonormal basis)
```

This is how QR decomposition works internally. Q is the orthonormal basis, R captures the projection coefficients. QR decomposition is used in:

- Solving linear systems (more stable than Gaussian elimination)
- Computing eigenvalues (QR algorithm)
- Least-squares regression (the standard numerical method)

#### Own notes

Help me understand the Gram-Schmidt process.

● Gram-Schmidt is the projection idea used over and over. For each new vector: **remove its shadows on the directions you already have, keep what's left, scale it to length 1.** What's left is perpendicular to everything before it, by construction.

**The one idea behind every step**

From the projection section: `a − proj_b(a)` is perpendicular to `b`. Gram-Schmidt applies that to each new vector, against every `u` already found.

The `u` vectors have length 1, so `u·u = 1` and the projection formula gets simpler:

```text
proj_u(v) = (v·u / u·u) * u = (v·u) * u
```

That's why the lesson's pseudocode has no division: `w2 = v2 − (v2·u1) u1`.

```mermaid
graph TD
    V["Next input vector v"] --> S["Subtract (v·u) u for every u already found"]
    S --> W["Residual w: perpendicular to all previous u"]
    W --> Z{"|w| ≈ 0?"}
    Z -->|"yes: v was a combination of earlier vectors"| SKIP["Skip it (nothing new)"]
    Z -->|"no"| N["u = w / |w| (length 1)"]
    N --> OUT["Add u to the orthonormal basis"]
    OUT --> V
```

**Worked example in 2D**

```text
v1 = [3, 1],  v2 = [2, 2]      (independent, but not perpendicular)

Step 1: normalize v1
  |v1| = sqrt(9 + 1) = sqrt(10)
  u1   = [3, 1] / sqrt(10) ≈ [0.95, 0.32]

Step 2: remove v2's shadow on u1, then normalize
  v2·u1  = (2·3 + 2·1) / sqrt(10) = 8 / sqrt(10) ≈ 2.53
  shadow = (v2·u1) u1 = (8/10) [3, 1] = [2.4, 0.8]
  w2     = v2 − shadow = [2, 2] − [2.4, 0.8] = [-0.4, 1.2]
  u2     = w2 / |w2| = [-1, 3] / sqrt(10) ≈ [-0.32, 0.95]

Check:
  u1·u2 = (3·(-1) + 1·3) / 10 = 0   ✓ perpendicular
  |u1| = |u2| = 1                   ✓ unit length
```

```mermaid
graph LR
    V1["v1 = [3, 1]"] -->|"÷ |v1|"| U1["u1 ≈ [0.95, 0.32]"]
    V2["v2 = [2, 2]"] --> M["minus shadow on u1: [2.4, 0.8]"]
    U1 -.->|"direction of the shadow"| M
    M --> W2["w2 = [-0.4, 1.2] (⟂ u1)"]
    W2 -->|"÷ |w2|"| U2["u2 ≈ [-0.32, 0.95]"]
```

In 3D, `v3` loses two shadows (on `u1` and `u2`), and so on. Each step removes one more shadow than the step before.

**Things worth knowing**

- **Same space, better axes.** `u1, u2` span the same plane as `v1, v2`. Gram-Schmidt keeps the space and only changes the basis to a perpendicular, unit-length one.
- **Order matters.** `u1` always points along `v1`. If you start from `v2`, you get a different (equally valid) orthonormal basis.
- **Why the inputs must be independent.** If `v3` is a combination of `v1` and `v2`, removing its shadows leaves `w3 = 0`. You can't divide by `|w3| = 0`. That's why the lesson's `gram_schmidt` code skips any `w` with magnitude below `1e-10`.
- **Why orthonormal bases are handy.** A vector's coordinates in the basis are just dot products, `x = (x·u1) u1 + (x·u2) u2 + ...`. There's no system of equations to solve.

**Where QR comes from**

Write each input vector in terms of the `u`'s. Step 2 above says `v2 = (v2·u1) u1 + |w2| u2`, and step 1 says `v1 = |v1| u1`. As matrices, with the vectors as columns:

```text
A = [v1 v2] = [u1 u2] · [ |v1|   v2·u1 ]  =  Q · R
                        [  0     |w2|  ]

              ≈ [0.95 -0.32] · [3.16  2.53]  =  [3  2]
                [0.32  0.95]   [0     1.26]     [1  2]
```

- **Q** holds the orthonormal `u`'s.
- **R** holds the shadow sizes (the projection coefficients) and the residual lengths.
- **R is upper triangular** because `v_k` only uses `u1 ... uk`. Later `u`'s don't exist yet when `v_k` is processed, so the entries below the diagonal are 0.

**Two small caveats in the lesson text**

- The pseudocode subtracts every shadow of the original `v3` ("classical" Gram-Schmidt). The Python code updates `w` after each subtraction ("modified" Gram-Schmidt). Both give the same answer in exact math. The modified version loses less precision to floating-point rounding.
- "This is how QR decomposition works internally" is true as an idea, but NumPy's `np.linalg.qr` (via LAPACK) uses Householder reflections, which are more numerically stable. The result has the same meaning: `Q` orthonormal and `R` upper triangular, though some columns may have flipped signs.

```figure
eigen-directions
```

## Build It

### Step 1: Vectors from scratch (Python)

```python
class Vector:
    def __init__(self, components):
        self.components = list(components)
        self.dim = len(self.components)

    def __add__(self, other):
        return Vector([a + b for a, b in zip(self.components, other.components)])

    def __sub__(self, other):
        return Vector([a - b for a, b in zip(self.components, other.components)])

    def dot(self, other):
        return sum(a * b for a, b in zip(self.components, other.components))

    def magnitude(self):
        return sum(x**2 for x in self.components) ** 0.5

    def normalize(self):
        mag = self.magnitude()
        return Vector([x / mag for x in self.components])

    def cosine_similarity(self, other):
        return self.dot(other) / (self.magnitude() * other.magnitude())

    def __repr__(self):
        return f"Vector({self.components})"


a = Vector([1, 2, 3])
b = Vector([4, 5, 6])

print(f"a + b = {a + b}")
print(f"a · b = {a.dot(b)}")
print(f"|a| = {a.magnitude():.4f}")
print(f"cosine similarity = {a.cosine_similarity(b):.4f}")
```

### Step 2: Matrices from scratch (Python)

```python
class Matrix:
    def __init__(self, rows):
        self.rows = [list(row) for row in rows]
        self.shape = (len(self.rows), len(self.rows[0]))

    def __matmul__(self, other):
        if isinstance(other, Vector):
            return Vector([
                sum(self.rows[i][j] * other.components[j] for j in range(self.shape[1]))
                for i in range(self.shape[0])
            ])
        rows = []
        for i in range(self.shape[0]):
            row = []
            for j in range(other.shape[1]):
                row.append(sum(
                    self.rows[i][k] * other.rows[k][j]
                    for k in range(self.shape[1])
                ))
            rows.append(row)
        return Matrix(rows)

    def transpose(self):
        return Matrix([
            [self.rows[j][i] for j in range(self.shape[0])]
            for i in range(self.shape[1])
        ])

    def __repr__(self):
        return f"Matrix({self.rows})"


rotation_90 = Matrix([[0, -1], [1, 0]])
point = Vector([3, 1])

rotated = rotation_90 @ point
print(f"Original: {point}")
print(f"Rotated 90°: {rotated}")
```

### Step 3: Why this matters for AI

```python
import random

random.seed(42)
weights = Matrix([[random.gauss(0, 0.1) for _ in range(3)] for _ in range(2)])
input_vector = Vector([1.0, 0.5, -0.3])

output = weights @ input_vector
print(f"Input (3D): {input_vector}")
print(f"Output (2D): {output}")
print("This is what a neural network layer does -- matrix multiplication.")
```

### Step 4: Julia version

```julia
a = [1.0, 2.0, 3.0]
b = [4.0, 5.0, 6.0]

println("a + b = ", a + b)
println("a · b = ", a ⋅ b)       # Julia supports unicode operators
println("|a| = ", √(a ⋅ a))
println("cosine = ", (a ⋅ b) / (√(a ⋅ a) * √(b ⋅ b)))

# Matrix-vector multiplication
W = [0.1 -0.2 0.3; 0.4 0.5 -0.1]
x = [1.0, 0.5, -0.3]
println("Wx = ", W * x)
println("This is a neural network layer.")
```

### Step 5: Linear independence and projection from scratch (Python)

```python
def is_linearly_independent(vectors):
    n = len(vectors)
    dim = len(vectors[0].components)
    mat = Matrix([v.components[:] for v in vectors])
    rows = [row[:] for row in mat.rows]
    rank = 0
    for col in range(dim):
        pivot = None
        for row in range(rank, len(rows)):
            if abs(rows[row][col]) > 1e-10:
                pivot = row
                break
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        scale = rows[rank][col]
        rows[rank] = [x / scale for x in rows[rank]]
        for row in range(len(rows)):
            if row != rank and abs(rows[row][col]) > 1e-10:
                factor = rows[row][col]
                rows[row] = [rows[row][j] - factor * rows[rank][j] for j in range(dim)]
        rank += 1
    return rank == n


def project(a, b):
    scalar = a.dot(b) / b.dot(b)
    return Vector([scalar * x for x in b.components])


def gram_schmidt(vectors):
    orthonormal = []
    for v in vectors:
        w = v
        for u in orthonormal:
            proj = project(w, u)
            w = w - proj
        if w.magnitude() < 1e-10:
            continue
        orthonormal.append(w.normalize())
    return orthonormal


v1 = Vector([1, 0, 0])
v2 = Vector([1, 1, 0])
v3 = Vector([1, 1, 1])
basis = gram_schmidt([v1, v2, v3])
for i, u in enumerate(basis):
    print(f"u{i+1} = {u}")
    print(f"  |u{i+1}| = {u.magnitude():.6f}")

print(f"u1 · u2 = {basis[0].dot(basis[1]):.6f}")
print(f"u1 · u3 = {basis[0].dot(basis[2]):.6f}")
print(f"u2 · u3 = {basis[1].dot(basis[2]):.6f}")
```

## Use It

Now the same thing with NumPy -- what you'll actually use in practice:

```python
import numpy as np

a = np.array([1, 2, 3], dtype=float)
b = np.array([4, 5, 6], dtype=float)

print(f"a + b = {a + b}")
print(f"a · b = {np.dot(a, b)}")
print(f"|a| = {np.linalg.norm(a):.4f}")
print(f"cosine = {np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)):.4f}")

W = np.random.randn(2, 3) * 0.1
x = np.array([1.0, 0.5, -0.3])
print(f"Wx = {W @ x}")
```

### Rank, Projection, and QR with NumPy

```python
import numpy as np

A = np.array([[1, 2], [2, 4]])
print(f"Rank: {np.linalg.matrix_rank(A)}")

a = np.array([3, 4])
b = np.array([1, 0])
proj = (np.dot(a, b) / np.dot(b, b)) * b
print(f"Projection of {a} onto {b}: {proj}")

Q, R = np.linalg.qr(np.random.randn(3, 3))
print(f"Q is orthogonal: {np.allclose(Q @ Q.T, np.eye(3))}")
print(f"R is upper triangular: {np.allclose(R, np.triu(R))}")
```

### PyTorch -- Tensors Are Vectors with Autodiff

```python
import torch

x = torch.randn(3, requires_grad=True)
y = torch.tensor([1.0, 0.0, 0.0])

similarity = torch.dot(x, y)
similarity.backward()

print(f"x = {x.data}")
print(f"y = {y.data}")
print(f"dot product = {similarity.item():.4f}")
print(f"d(dot)/dx = {x.grad}")
```

The gradient of the dot product with respect to x is just y. PyTorch computed this automatically. Every operation in a neural network is built from operations like this -- matrix multiplies, dot products, projections -- and autodiff tracks gradients through all of them.

You just built from scratch what NumPy does in one line. Now you know what's happening under the hood.

## Ship It

This lesson produces:

- `outputs/prompt-linear-algebra-tutor.md` -- a prompt for AI assistants to teach linear algebra through geometric intuition

## Connections

Everything in this lesson connects to specific parts of modern AI:

| Concept             | Where it shows up                                               |
| ------------------- | --------------------------------------------------------------- |
| Dot product         | Attention scores in transformers, cosine similarity in RAG      |
| Matrix multiply     | Every neural network layer, every linear transformation         |
| Linear independence | Feature selection, avoiding multicollinearity                   |
| Rank                | Determining if a system is solvable, LoRA (low-rank adaptation) |
| Projection          | Linear regression (projecting onto column space), PCA           |
| Gram-Schmidt / QR   | Numerical solvers, eigenvalue computation                       |
| Orthonormal basis   | Stable numerical computation, whitening transforms              |

LoRA deserves special mention. It fine-tunes large language models by decomposing weight updates into low-rank matrices. Instead of updating a 4096x4096 weight matrix (16M parameters), LoRA updates two matrices of size 4096x16 and 16x4096 (131K parameters). The rank-16 constraint means LoRA assumes the weight update lives in a 16-dimensional subspace of the full 4096-dimensional space. That is linear algebra doing real work.

## Exercises

1. Implement `Vector.angle_between(other)` that returns the angle in degrees between two vectors
2. Create a 2D scaling matrix that doubles the x-coordinate and triples the y-coordinate, then apply it to the vector [1, 1]
3. Given 5 random word-like vectors (dimension 50), find the two most similar using cosine similarity
4. Verify that the Gram-Schmidt output is truly orthonormal: check that every pair has dot product 0 and every vector has magnitude 1
5. Create a 3x3 matrix with rank 2. Verify using the `rank()` method. Then explain what geometric object the columns span.
6. Project the vector [1, 2, 3] onto [1, 1, 1]. What does the result represent geometrically?

## Key Terms

| Term                | What people say              | What it actually means                                                     |
| ------------------- | ---------------------------- | -------------------------------------------------------------------------- |
| Vector              | "An arrow"                   | A list of numbers representing a point or direction in n-dimensional space |
| Matrix              | "A table of numbers"         | A transformation that maps vectors from one space to another               |
| Dot product         | "Multiply and sum"           | A measure of how aligned two vectors are -- the core of similarity search  |
| Embedding           | "Some AI magic"              | A vector that represents the meaning of something (word, image, user)      |
| Linear independence | "They don't overlap"         | No vector in the set can be written as a combination of the others         |
| Rank                | "How many dimensions"        | The number of linearly independent columns (or rows) in a matrix           |
| Projection          | "The shadow"                 | The component of one vector in the direction of another                    |
| Basis               | "The coordinate axes"        | A minimal set of independent vectors that span the space                   |
| Orthonormal         | "Perpendicular unit vectors" | Vectors that are mutually perpendicular and each have length 1             |
