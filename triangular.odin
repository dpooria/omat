package omat

import "base:builtin"

import ob "openblas"

// see linalg.odin for the conventions


is_square :: #force_inline proc(A: Tensor($T, 2)) -> bool {
    return A.shape[0] == A.shape[1]
}

// A == A^H (A == A^T for real types) up to an absolute tolerance
is_hermitian :: proc(A: Tensor($T, 2), tol := 0.0) -> bool {
    if !is_square(A) {
        return false
    }
    n := A.shape[0]
    rs, cs := A.strides[0], A.strides[1]
    for i in 0 ..< n {
        for j in i ..< n {
            if f64(builtin.abs(A.data[i * rs + j * cs] - conjugate(A.data[j * rs + i * cs]))) >
               tol {
                return false
            }
        }
    }
    return true
}

// Overwrites one triangle of a square A (or view) with the conjugate of the other
fill_hermitian :: proc(A: Tensor($T, 2), from: ob.UpLo) -> Tensor(T, 2) {
    n := A.shape[0]
    rs, cs := A.strides[0], A.strides[1]
    for i in 0 ..< n {
        for j in 0 ..< i {
            if from == .Upper {
                A.data[i * rs + j * cs] = conjugate(A.data[j * rs + i * cs])
            } else {
                A.data[j * rs + i * cs] = conjugate(A.data[i * rs + j * cs])
            }
        }
    }
    return A
}

// triangles

// Zeroes the entries above diagonal k (k > 0 above the main diagonal, k < 0 below it)
itril :: proc(A: Tensor($T, 2), k := 0) -> Tensor(T, 2) {
    m, n := A.shape[0], A.shape[1]
    for i in 0 ..< m {
        for j in builtin.max(i + k + 1, 0) ..< n {
            A.data[i * A.strides[0] + j * A.strides[1]] = 0
        }
    }
    return A
}

// Zeroes the entries below diagonal k
itriu :: proc(A: Tensor($T, 2), k := 0) -> Tensor(T, 2) {
    m, n := A.shape[0], A.shape[1]
    for i in 0 ..< m {
        for j in 0 ..< builtin.min(i + k, n) {
            A.data[i * A.strides[0] + j * A.strides[1]] = 0
        }
    }
    return A
}

// The lower triangle of A from diagonal k down, as numpy's tril
@(require_results)
tril :: proc(A: Tensor($T, 2), k := 0, allocator := context.allocator) -> Tensor(T, 2) {
    L := tensor_copy(A, allocator)
    itril(L, k)
    return L
}

// The upper triangle of A from diagonal k up, as numpy's triu
@(require_results)
triu :: proc(A: Tensor($T, 2), k := 0, allocator := context.allocator) -> Tensor(T, 2) {
    U := tensor_copy(A, allocator)
    itriu(U, k)
    return U
}

// b = A b for triangular A (only its uplo triangle is read), in place in b or every row of B;
// e.g. correlated samples L z from a Cholesky factor.
idot_triangular :: proc(
    A: Tensor($T, 2),
    B: Tensor(T, $M),
    uplo := ob.UpLo.Lower,
) -> Tensor(T, M) where M == 1 ||
    M == 2 {
    assert_bound(is_square(A), "dot_triangular: A must be square")
    n := A.shape[0]
    assertf_bound(
        B.shape[M - 1] == n,
        "dot_triangular: rows of B must have the length of A. %v != %v",
        B.shape[M - 1],
        n,
    )
    nrhs := ob.blasint(1 when M == 1 else B.shape[0])
    // as rows: b^T A^T
    ob.trmm(
        .RowMajor,
        .Right,
        uplo,
        .Trans,
        .NonUnit,
        nrhs,
        ob.blasint(n),
        T(1),
        raw_data(A.data),
        ob.blasint(leading_dimension(A)),
        raw_data(B.data),
        ob.blasint(leading_dimension(B)),
    )
    return B
}

@(require_results)
dot_triangular :: proc(
    A: Tensor($T, 2),
    B: Tensor(T, $M),
    uplo := ob.UpLo.Lower,
    allocator := context.allocator,
) -> Tensor(T, M) where M == 1 ||
    M == 2 {
    X := tensor_copy(B, allocator)
    idot_triangular(A, X, uplo)
    return X
}

