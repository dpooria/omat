package omat

import ob "openblas"

// cho_solve, solve_triangular: reuse a factorization for many right-hand sides
// see linalg.odin for the conventions

// Solves A x = b for b a vector or for every row of B, with L from cholesky(A); x replaces b.
// Only the lower triangle of L is read.
icho_solve :: proc(L: Tensor($T, 2), B: Tensor(T, $M)) -> Tensor(T, M) where M == 1 || M == 2 {
    assert_bound(is_square(L), "cho_solve: L must be square")
    n := L.shape[0]
    assertf_bound(
        B.shape[M - 1] == n,
        "cho_solve: rows of B must have the length of L; %v != %v",
        B.shape[M - 1],
        n,
    )
    N := ob.blasint(n)
    nrhs := ob.blasint(1 when M == 1 else B.shape[0])
    // LAPACK sees conj(A) = U^H U with U = L^T, so it solves for conj(x)
    iconjugate(B)
    ldl, ldb := ob.blasint(leading_dimension(L)), ob.blasint(leading_dimension(B))
    info := ob.potrs(.ColMajor, .Upper, N, nrhs, raw_data(L.data), ldl, raw_data(B.data), ldb)
    assert(info == 0, "cho_solve: invalid argument")
    iconjugate(B)
    return B
}

@(require_results)
cho_solve :: proc(
    L: Tensor($T, 2),
    B: Tensor(T, $M),
    allocator := context.allocator,
) -> Tensor(T, M) where M == 1 ||
    M == 2 {
    X := tensor_copy(B, allocator)
    icho_solve(L, X)
    return X
}

// Solves A x = b for triangular A (only its uplo triangle is read), in place in b or every row
// of B.
isolve_triangular :: proc(
    A: Tensor($T, 2),
    B: Tensor(T, $M),
    uplo := ob.UpLo.Lower,
) -> Tensor(T, M) where M == 1 ||
    M == 2 {
    assert_bound(is_square(A), "solve_triangular: A must be square")
    n := A.shape[0]
    assertf_bound(
        B.shape[M - 1] == n,
        "solve_triangular: rows of B must have the length of A; %v != %v",
        B.shape[M - 1],
        n,
    )
    nrhs := ob.blasint(1 when M == 1 else B.shape[0])
    // as rows: x^T = b^T A^-T
    ob.trsm(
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
solve_triangular :: proc(
    A: Tensor($T, 2),
    B: Tensor(T, $M),
    uplo := ob.UpLo.Lower,
    allocator := context.allocator,
) -> Tensor(T, M) where M == 1 ||
    M == 2 {
    X := tensor_copy(B, allocator)
    isolve_triangular(A, X, uplo)
    return X
}

// Solves A x = b for b a vector or for every row of B, leaving the factors in A and x in B.
isolve :: proc(
    A: Tensor($T, 2),
    B: Tensor(T, $M),
    kind := MatrixKind.General,
) -> LinalgError where M == 1 ||
    M == 2 {
    assert_bound(is_square(A), "solve: A must be square")
    n := A.shape[0]
    assertf_bound(
        B.shape[M - 1] == n,
        "solve: expected B's last dimension to be %v, got %v",
        n,
        B.shape[M - 1],
    )

    factored, err := try_cholesky(A, kind)
    if err != nil {
        return err
    }
    if factored {
        icho_solve(A, B)
        return .None
    }

    // LAPACK factors A^T, so solving with its transpose gives A x = b
    N := ob.blasint(n)
    nrhs := ob.blasint(1 when M == 1 else B.shape[0])
    ipiv := make([]ob.blasint, n)
    defer delete(ipiv)
    a, lda, ldb :=
        raw_data(A.data), ob.blasint(leading_dimension(A)), ob.blasint(leading_dimension(B))
    err = lapack_error(ob.getrf(.ColMajor, N, N, a, lda, raw_data(ipiv)), .Singular)
    if err != nil {
        return err
    }
    info := ob.getrs(.ColMajor, .Trans, N, nrhs, a, lda, raw_data(ipiv), raw_data(B.data), ldb)
    return lapack_error(info, .Singular)
}

@(require_results)
solve :: proc(
    A: Tensor($T, 2),
    B: Tensor(T, $M),
    kind := MatrixKind.General,
    allocator := context.allocator,
) -> (
    Tensor(T, M),
    LinalgError,
) where M == 1 ||
    M == 2 {
    factors := tensor_copy(A)
    defer tensor_destroy(&factors)
    X := tensor_copy(B, allocator)
    err := isolve(factors, X, kind)
    return X, err
}
