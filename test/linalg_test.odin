package test

import "core:math"
import "core:testing"

import om ".."

@(test)
linalg_inv :: proc(t: ^testing.T) {
    n :: 6
    A := om.randn(complex128, [2]int{n, n})
    defer om.tensor_destroy(&A)
    Ai, err := om.inv(A)
    defer om.tensor_destroy(&Ai)
    testing.expect_value(t, err, om.LinalgError.None)

    I := om.dot(A, Ai)
    defer om.tensor_destroy(&I)
    for i in 0 ..< n {
        for j in 0 ..< n {
            want := complex128(1) if i == j else 0
            testing.expect(t, abs(I.data[i * n + j] - want) < 1e-12)
        }
    }
}

@(test)
linalg_cholesky :: proc(t: ^testing.T) {
    n :: 5
    A := random_hpd(complex128, n)
    defer om.tensor_destroy(&A)
    L, err := om.cholesky(A)
    defer om.tensor_destroy(&L)
    testing.expect_value(t, err, om.LinalgError.None)

    LLh := om.dot(L, L, transB = .ConjTrans)
    defer om.tensor_destroy(&LLh)
    for i in 0 ..< n {
        for j in 0 ..< n {
            testing.expect(t, abs(LLh.data[i * n + j] - A.data[i * n + j]) < 1e-12)
            if j > i {
                testing.expect_value(t, L.data[i * n + j], 0)
            }
        }
    }

    N := om.identity(f64, 3)
    defer om.tensor_destroy(&N)
    N.data[4] = -1
    LN, errn := om.cholesky(N)
    defer om.tensor_destroy(&LN)
    testing.expect_value(t, errn, om.LinalgError.Not_Positive_Definite)
}

@(test)
linalg_matrix_functions :: proc(t: ^testing.T) {
    n :: 6
    A := random_hpd(complex128, n)
    defer om.tensor_destroy(&A)
    w, V, _ := om.eigh(A)
    defer om.tensor_destroy(&w)
    defer om.tensor_destroy(&V)
    R := om.from_eigh(w, V)
    defer om.tensor_destroy(&R)
    for x, i in R.data {
        testing.expect(t, abs(x - A.data[i]) < 1e-10)
    }

    S := random_hpd(f64, n)
    defer om.tensor_destroy(&S)
    sq, err := om.funmh(S, math.sqrt_f64)
    defer om.tensor_destroy(&sq)
    testing.expect_value(t, err, om.LinalgError.None)
    sq2 := om.dot(sq, sq)
    defer om.tensor_destroy(&sq2)
    for x, i in sq2.data {
        testing.expect(t, abs(x - S.data[i]) < 1e-10)
    }
}

@(test)
linalg_orthonormalize :: proc(t: ^testing.T) {
    k, n :: 4, 20
    psi := om.randn(complex128, [2]int{k, n})
    defer om.tensor_destroy(&psi)
    Q := om.orthonormalize(psi)
    defer om.tensor_destroy(&Q)

    G := om.dot(Q, Q, transB = .ConjTrans)
    defer om.tensor_destroy(&G)
    for i in 0 ..< k {
        for j in 0 ..< k {
            want := complex128(1) if i == j else 0
            testing.expect(t, abs(G.data[i * k + j] - want) < 1e-12)
        }
    }
    // the first row keeps its direction
    ratio := psi.data[0] / Q.data[0]
    for j in 0 ..< n {
        testing.expect(t, abs(psi.data[j] - ratio * Q.data[j]) < 1e-12)
    }
}

@(test)
linalg_lstsq_pinv :: proc(t: ^testing.T) {
    // overdetermined: the residual is orthogonal to the columns of A
    m, n :: 9, 4
    A := om.randn(f64, [2]int{m, n})
    defer om.tensor_destroy(&A)
    b := om.randn(f64, [1]int{m})
    defer om.tensor_destroy(&b)
    x, rank, err := om.lstsq(A, b)
    defer om.tensor_destroy(&x)
    testing.expect_value(t, err, om.LinalgError.None)
    testing.expect_value(t, rank, n)
    r := om.dot(A, x)
    defer om.tensor_destroy(&r)
    om.isubtract(&r, b)
    g := om.dot(r, A)
    defer om.tensor_destroy(&g)
    for v in g.data {
        testing.expect(t, abs(v) < 1e-12)
    }

    // pinv(A) b gives the same x
    P, errp := om.pinv(A)
    defer om.tensor_destroy(&P)
    testing.expect_value(t, errp, om.LinalgError.None)
    testing.expect_value(t, P.shape, [2]int{n, m})
    xp := om.dot(P, b)
    defer om.tensor_destroy(&xp)
    for v, i in xp.data {
        testing.expect(t, abs(v - x.data[i]) < 1e-12)
    }

    // rank deficient and wide, several right-hand sides as rows
    W := om.randn(complex128, [2]int{3, 6})
    defer om.tensor_destroy(&W)
    for j in 0 ..< 6 {
        W.data[2 * 6 + j] = W.data[j] + W.data[6 + j]
    }
    Bw := om.randn(complex128, [2]int{2, 3})
    defer om.tensor_destroy(&Bw)
    Xw, rankw, errw := om.lstsq(W, Bw)
    defer om.tensor_destroy(&Xw)
    testing.expect_value(t, errw, om.LinalgError.None)
    testing.expect_value(t, rankw, 2)
    testing.expect_value(t, Xw.shape, [2]int{2, 6})
    Pw, _ := om.pinv(W)
    defer om.tensor_destroy(&Pw)
    for i in 0 ..< 2 {
        bi := om.view_row(Bw, i)
        xi := om.dot(Pw, bi)
        defer om.tensor_destroy(&xi)
        for v, j in xi.data {
            testing.expect(t, abs(v - row(Xw, i)[j]) < 1e-10)
        }
    }
}

@(test)
linalg_det_norm_trace :: proc(t: ^testing.T) {
    A := om.zeros(f64, [2]int{3, 3})
    defer om.tensor_destroy(&A)
    copy(A.data, []f64{0, 2, 1, 3, 1, 0, 1, 1, 1}) // det = -4
    testing.expect(t, abs(om.det(A) + 4) < 1e-12)
    testing.expect_value(t, om.trace(A), 2.0)
    testing.expect(t, abs(om.norm(A) - math.sqrt_f64(18)) < 1e-12)

    // complex: det is the product of the eigenvalues
    C := om.randn(complex128, [2]int{5, 5})
    defer om.tensor_destroy(&C)
    w, _ := om.eigvals(C)
    defer om.tensor_destroy(&w)
    want := complex128(1)
    for x in w.data {
        want *= x
    }
    testing.expect(t, abs(om.det(C) - want) < 1e-10)

    S := om.zeros(f32, [2]int{2, 2})
    defer om.tensor_destroy(&S)
    sign, logabs := om.slogdet(S)
    testing.expect_value(t, sign, 0)
    testing.expect(t, math.is_inf(logabs, -1))
}

@(test)
linalg_propagator :: proc(t: ^testing.T) {
    // exp(-i H dt) from complex weights: unitary, and e^{-i w dt} on each eigenvector
    n :: 6
    dt :: 0.3
    H := random_hpd(complex128, n)
    defer om.tensor_destroy(&H)
    w, V, _ := om.eigh(H)
    defer om.tensor_destroy(&w)
    defer om.tensor_destroy(&V)
    phases := om.zeros(complex128, [1]int{n})
    defer om.tensor_destroy(&phases)
    for x, i in w.data {
        phases.data[i] = complex(math.cos(x * dt), -math.sin(x * dt))
    }
    P := om.from_eigh(phases, V)
    defer om.tensor_destroy(&P)

    I := om.dot(P, P, transB = .ConjTrans)
    defer om.tensor_destroy(&I)
    for i in 0 ..< n {
        for j in 0 ..< n {
            want := complex128(1) if i == j else 0
            testing.expect(t, abs(I.data[i * n + j] - want) < 1e-12)
        }
    }
    for i in 0 ..< n {
        v := row(V, i)
        testing.expect(t, residual(P, v, phases.data[i], v) < 1e-12)
    }
}

