package test

import "core:testing"

import om ".."

@(test)
linalg_solve :: proc(t: ^testing.T) {
    n :: 7
    A := om.randn(f64, [2]int{n, n})
    defer om.tensor_destroy(&A)
    b := om.randn(f64, [1]int{n})
    defer om.tensor_destroy(&b)
    x, err := om.solve(A, b)
    defer om.tensor_destroy(&x)
    testing.expect_value(t, err, om.LinalgError.None)
    testing.expect(t, residual(A, x.data, 1, b.data) < 1e-12)

    // every row of B is a right-hand side
    Ac := om.randn(complex64, [2]int{n, n})
    defer om.tensor_destroy(&Ac)
    B := om.randn(complex64, [2]int{3, n})
    defer om.tensor_destroy(&B)
    X, errc := om.solve(Ac, B)
    defer om.tensor_destroy(&X)
    testing.expect_value(t, errc, om.LinalgError.None)
    for i in 0 ..< 3 {
        testing.expect(t, residual(Ac, row(X, i), 1, row(B, i)) < 1e-4)
    }

    S := om.zeros(f64, [2]int{2, 2})
    defer om.tensor_destroy(&S)
    s := om.ones(f64, [1]int{2})
    defer om.tensor_destroy(&s)
    xs, errs := om.solve(S, s)
    defer om.tensor_destroy(&xs)
    testing.expect_value(t, errs, om.LinalgError.Singular)
}

@(test)
linalg_solve_kinds :: proc(t: ^testing.T) {
    n :: 6
    A := random_hpd(complex128, n)
    defer om.tensor_destroy(&A)
    b := om.randn(complex128, [1]int{n})
    defer om.tensor_destroy(&b)
    testing.expect(t, om.is_hermitian(A))

    for kind in om.MatrixKind {
        x, err := om.solve(A, b, kind)
        defer om.tensor_destroy(&x)
        testing.expect_value(t, err, om.LinalgError.None)
        testing.expect(t, residual(A, x.data, 1, b.data) < 1e-12)

        Ai, erri := om.inv(A, kind)
        defer om.tensor_destroy(&Ai)
        testing.expect_value(t, erri, om.LinalgError.None)
        I := om.dot(A, Ai)
        defer om.tensor_destroy(&I)
        for i in 0 ..< n {
            for j in 0 ..< n {
                want := complex128(1) if i == j else 0
                testing.expect(t, abs(I.data[i * n + j] - want) < 1e-12)
            }
        }
    }

    // Hermitian but indefinite: Detect falls back to LU, Positive_Definite reports it
    H := om.zeros(f64, [2]int{2, 2})
    defer om.tensor_destroy(&H)
    copy(H.data, []f64{1, 2, 2, 1})
    h := om.ones(f64, [1]int{2})
    defer om.tensor_destroy(&h)
    xd, errd := om.solve(H, h, .Detect)
    defer om.tensor_destroy(&xd)
    testing.expect_value(t, errd, om.LinalgError.None)
    testing.expect(t, residual(H, xd.data, 1, h.data) < 1e-12)
    xp, errp := om.solve(H, h, .Positive_Definite)
    defer om.tensor_destroy(&xp)
    testing.expect_value(t, errp, om.LinalgError.Not_Positive_Definite)

    H.data[1] = 3
    testing.expect(t, !om.is_hermitian(H))
    testing.expect(t, om.is_hermitian(H, tol = 1))
}


@(test)
linalg_factor_solves :: proc(t: ^testing.T) {
    n :: 7
    A := random_hpd(complex128, n)
    defer om.tensor_destroy(&A)
    L, _ := om.cholesky(A)
    defer om.tensor_destroy(&L)

    B := om.randn(complex128, [2]int{3, n})
    defer om.tensor_destroy(&B)
    X := om.cho_solve(L, B)
    defer om.tensor_destroy(&X)
    for i in 0 ..< 3 {
        testing.expect(t, residual(A, row(X, i), 1, row(B, i)) < 1e-10)
    }

    b := om.randn(complex128, [1]int{n})
    defer om.tensor_destroy(&b)
    y := om.solve_triangular(L, b)
    defer om.tensor_destroy(&y)
    testing.expect(t, residual(L, y.data, 1, b.data) < 1e-10)

    Lh := om.transpose(L, .ConjTrans)
    defer om.tensor_destroy(&Lh)
    z := om.solve_triangular(Lh, b, .Upper)
    defer om.tensor_destroy(&z)
    testing.expect(t, residual(Lh, z.data, 1, b.data) < 1e-10)
}
