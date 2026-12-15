import matrices
import numpy as np

# Verify the inverse. Multiply A @ A.inverse_2x2() and confirm you get the identity matrix.
# Try it with three different 2x2 matrices. What happens when the determinant is zero?


def ex1():
    print("\n" + "=" * 60)
    print("Exercise 1")
    print("=" * 60)

    a = matrices.Matrix(([1, 2], [2, 1]))
    print("a", a)
    print("det(a)", a.determinant())
    print("a @ a-1", a.matmul(a.inverse_2x2()))

    try:
        b = matrices.Matrix(([2, 1], [2, 1]))
        print("b", b)
        print("det(b)", b.determinant())
        print("b @ b-1", b.matmul(b.inverse_2x2()))
    except Exception as e:
        print("Error trying to do b @ b-1")
        print(e)

# Implement 3x3 inverse. Extend the Matrix class to compute inverses for 3x3 matrices using the adjugate method.
# Test it against NumPy’s np.linalg.inv.
# A^(−1) = (1/det(A))1 * adj(A)


def minor_submatrix(m, i, j):
    return matrices.Matrix(([row[:j] + row[j+1:] for k, row in enumerate(m) if k != i]))


def cofactor_matrix(m):
    n = len(m)
    if n == 1:
        # by convention, the minor of a 1x1 matrix is an empty determinant = 1
        return [[1]]
    return matrices.Matrix([[(-1) ** (i + j) * minor_submatrix(m, i, j).determinant()
                             for j in range(n)]
                            for i in range(n)]
                           )


def inverse(m):
    adjugate = cofactor_matrix(m).transpose()
    return adjugate.scalar_multiply(1/matrices.Matrix(m).determinant())


def ex2():
    print("\n" + "=" * 60)
    print("Exercise 2")
    print("=" * 60)

    a = matrices.Matrix(([1, 0, 3], [0, 2, 0], [0, 2, 3]))
    print("Determinant of A", a.determinant())
    inv1 = inverse(a.data)
    print("Inverse using adjugate: ", inv1)
    inv2 = np.linalg.inv(a.data)
    print("Inverse using numpy", inv2)

    result = all([all([inv1.data[i][j] == inv2[i][j]
                 for j in range(a.rows)]) for i in range(a.rows)])
    print("Result: ", result)
    return result


if __name__ == "__main__":
    ex1()
    ex2()
