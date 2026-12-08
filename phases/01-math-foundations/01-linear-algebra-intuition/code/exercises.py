import vectors


def main():
    a = vectors.Vector([1, 2, 3])
    b = vectors.Vector([1, 1, 1])
    aprojb = a.project_onto(b)
    residual = a - aprojb

    print("a projected onto b is:", aprojb)
    print("residual is:", residual)
    print("residual . b:", residual.dot(b))


if __name__ == "__main__":
    main()
