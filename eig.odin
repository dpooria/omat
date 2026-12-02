package omat

import "base:intrinsics"

import ob "openblas"

// eigh: Hermitian (real symmetric) eigenproblems, eigenvalues in ascending order
// see linalg.odin for the conventions

// Eigenpairs first ..< first + len(w) of A v = w v (first = 0: the lowest), with orthonormal
// eigenvectors as the rows of V, shaped (len(w), n), or V = nil for eigenvalues only. Destroys A,
// of which only the upper triangle is read. Few eigenpairs cost much less than all of them.
ieigh_standard :: proc(
    A: ^Tensor($T, 2),
    w: ^Tensor(intrinsics.type_elem_type(T), 1),
    V: ^Tensor(T, 2),
    first := 0,
) -> LinalgError {
    assert_bound(is_square(A^), "eigh: A must be square")
    n, k := A.shape[0], w.shape[0]
    assertf_bound(
        0 <= first && first + k <= n,
        "eigh: eigenpairs out of range; %v < 0 | %v > %v",
        first,
        first + k,
        n,
    )
    assert_bound(V == nil || V.shape == {k, n}, "eigh: V must have shape (len(w), n)")
    if k == 0 {
        return .None
    }

    // heevr fills all n entries of its w
    all := make([]intrinsics.type_elem_type(T), n)
    defer delete(all)
    isuppz := make([]ob.blasint, 2 * k)
    defer delete(isuppz)

    N, lda := ob.blasint(n), ob.blasint(leading_dimension(A^))
    job := ob.JobZ.Vectors if V != nil else .NoVectors
    z := raw_data(V.data) if V != nil else nil
    ldz := ob.blasint(leading_dimension(V^)) if V != nil else N
    found: ob.blasint
    // LAPACK sees conj(A), whose eigenvectors conj(v) it writes as columns: our rows
    info := ob.heevr(
        .ColMajor,
        job,
        .Indices,
        .Lower,
        N,
        raw_data(A.data),
        lda,
        0,
        0,
        ob.blasint(first + 1),
        ob.blasint(first + k),
        0,
        &found,
        raw_data(all),
        z,
        ldz,
        raw_data(isuppz),
    )
    for i in 0 ..< k {
        w.data[i * w.strides[0]] = all[i]
    }
    if V != nil {
        iconjugate(V)
    }
    return lapack_error(info, .No_Convergence)
}

// The same for A v = w B v with B positive definite, with v^H B v = 1; B is replaced with its
// Cholesky factor.
ieigh_generalized :: proc(
    A, B: ^Tensor($T, 2),
    w: ^Tensor(intrinsics.type_elem_type(T), 1),
    V: ^Tensor(T, 2),
    first := 0,
) -> LinalgError {
    assert_bound(
        is_square(A^) && B.shape == A.shape,
        "eigh: A and B must be square of the same shape",
    )
    N := ob.blasint(A.shape[0])
    lda, ldb := ob.blasint(leading_dimension(A^)), ob.blasint(leading_dimension(B^))
    b := raw_data(B.data)

    // With B = L L^H this is L^-1 A L^-H y = w y, and v = L^-H y
    err := lapack_error(ob.potrf(.ColMajor, .Lower, N, b, ldb), .Not_Positive_Definite)
    if err != nil {
        return err
    }
    info := ob.hegst(.ColMajor, 1, .Lower, N, raw_data(A.data), lda, b, ldb)
    assert(info == 0, "eigh: invalid argument")
    err = ieigh_standard(A, w, V, first)
    if err != nil || V == nil {
        return err
    }
    // ieigh_standard gave conj(y), and conj(L^-H y) = L^-T conj(y)
    K, ldv := ob.blasint(w.shape[0]), ob.blasint(leading_dimension(V^))
    ob.trsm(.ColMajor, .Left, .Lower, .Trans, .NonUnit, N, K, T(1), b, ldb, raw_data(V.data), ldv)
    return .None
}

ieigh :: proc {
    ieigh_standard,
    ieigh_generalized,
}

// count eigenpairs from the first in ascending order, count < 0 for all through the last; e.g.
// count = nbands for the occupied bands, first = n - k for the top k principal components.

@(require_results)
eigh_standard :: proc(
    A: Tensor($T, 2),
    first := 0,
    count := -1,
    allocator := context.allocator,
) -> (
    w: Tensor(intrinsics.type_elem_type(T), 1),
    V: Tensor(T, 2),
    err: LinalgError,
) {
    n := A.shape[0]
    k := count if count >= 0 else n - first
    a := tensor_copy(A)
    defer tensor_destroy(&a)
    w = zeros(intrinsics.type_elem_type(T), [1]int{k}, allocator)
    V = zeros(T, [2]int{k, n}, allocator)
    err = ieigh(&a, &w, &V, first)
    return w, V, err
}

@(require_results)
eigh_generalized :: proc(
    A, B: Tensor($T, 2),
    first := 0,
    count := -1,
    allocator := context.allocator,
) -> (
    w: Tensor(intrinsics.type_elem_type(T), 1),
    V: Tensor(T, 2),
    err: LinalgError,
) {
    n := A.shape[0]
    k := count if count >= 0 else n - first
    a, b := tensor_copy(A), tensor_copy(B)
    defer tensor_destroy(&a)
    defer tensor_destroy(&b)
    w = zeros(intrinsics.type_elem_type(T), [1]int{k}, allocator)
    V = zeros(T, [2]int{k, n}, allocator)
    err = ieigh(&a, &b, &w, &V, first)
    return w, V, err
}

// eigh(A) or eigh(A, B): eigenvalues w and eigenvectors as the rows of V
eigh :: proc {
    eigh_standard,
    eigh_generalized,
}

@(require_results)
eigvalsh_standard :: proc(
    A: Tensor($T, 2),
    first := 0,
    count := -1,
    allocator := context.allocator,
) -> (
    w: Tensor(intrinsics.type_elem_type(T), 1),
    err: LinalgError,
) {
    k := count if count >= 0 else A.shape[0] - first
    a := tensor_copy(A)
    defer tensor_destroy(&a)
    w = zeros(intrinsics.type_elem_type(T), [1]int{k}, allocator)
    no_vectors: ^Tensor(T, 2)
    err = ieigh(&a, &w, no_vectors, first)
    return w, err
}

@(require_results)
eigvalsh_generalized :: proc(
    A, B: Tensor($T, 2),
    first := 0,
    count := -1,
    allocator := context.allocator,
) -> (
    w: Tensor(intrinsics.type_elem_type(T), 1),
    err: LinalgError,
) {
    k := count if count >= 0 else A.shape[0] - first
    a, b := tensor_copy(A), tensor_copy(B)
    defer tensor_destroy(&a)
    defer tensor_destroy(&b)
    w = zeros(intrinsics.type_elem_type(T), [1]int{k}, allocator)
    no_vectors: ^Tensor(T, 2)
    err = ieigh(&a, &b, &w, no_vectors, first)
    return w, err
}

eigvalsh :: proc {
    eigvalsh_standard,
    eigvalsh_generalized,
}

// sum( w[i] v_i v_i^H ) from eigenpairs as rows of V, which may be a subset.
// Complex weights give non-Hermitian functions of A, e.g. exp(-i A t).
@(require_results)
from_eigh :: proc(
    w: Tensor($R, 1),
    V: Tensor($T, 2),
    allocator := context.allocator,
) -> Tensor(T, 2) where R == intrinsics.type_elem_type(T) ||
    R == T {
    k, n := V.shape[0], V.shape[1]
    assertf_bound(
        w.shape[0] == k,
        "from_eigh: w must have one entry per row of V; %v != %v",
        w.shape[0],
        k,
    )
    // Y = diag(w) conj(V)
    Y := conjugate(V)
    defer tensor_destroy(&Y)
    for i in 0 ..< k {
        wi := T(w.data[i * w.strides[0]])
        for j in 0 ..< n {
            Y.data[i * n + j] *= wi
        }
    }
    return dot_mm_default(V, Y, .Trans, .NoTrans, allocator)
}

// f(A) for Hermitian A, with f applied to the eigenvalues, e.g. math.sqrt_f64, math.exp_f64.
// Use eigh and from_eigh when f needs parameters.
@(require_results)
funmh :: proc(
    A: Tensor($T, 2),
    f: $F,
    allocator := context.allocator,
) -> (
    Tensor(T, 2),
    LinalgError,
) {
    w, V, err := eigh(A)
    defer tensor_destroy(&w)
    defer tensor_destroy(&V)
    for &x in w.data {
        x = f(x)
    }
    return from_eigh(w, V, allocator), err
}

// eig: general eigenproblems, complex eigenvalues in no particular order

// A v = w v, destroying A; V (nil for eigenvalues only) gets unit-norm eigenvectors as rows.
ieig :: proc(
    A: ^Tensor($T, 2),
    w: ^Tensor($C, 1),
    V: ^Tensor(C, 2),
) -> LinalgError where (T == C && intrinsics.type_is_complex(C)) ||
    (T == f32 && C == complex64) ||
    (T == f64 && C == complex128) {
    assert_bound(is_square(A^), "eig: A must be square")
    n := A.shape[0]
    assertf_bound(w.shape[0] == n, "eig: w must have length n; %v != %v", w.shape[0], n)
    assertf_bound(
        V == nil || V.shape == A.shape,
        "eig: V must have the shape of A; %v(V) != %v(A)",
        V.shape,
        A.shape,
    )
    job := ob.JobZ.Vectors if V != nil else .NoVectors
    a, N, lda := raw_data(A.data), ob.blasint(n), ob.blasint(leading_dimension(A^))

    // Our eigenvectors are the conjugated eigenvectors of the A^T passed to LAPACK
    when intrinsics.type_is_complex(T) {
        assert_contiguous(w^) // geev writes it
        vl := raw_data(V.data) if V != nil else nil
        ldvl := ob.blasint(leading_dimension(V^)) if V != nil else N
        info := ob.geev(.ColMajor, job, .NoVectors, N, a, lda, raw_data(w.data), vl, ldvl, nil, 1)
        if V != nil {
            iconjugate(V)
        }
        return lapack_error(info, .No_Convergence)
    } else {
        // real and imaginary parts of w, then the packed left eigenvectors
        scratch := make([]T, n * (2 + (n if V != nil else 0)))
        defer delete(scratch)
        wr, wi, vl := scratch[:n], scratch[n:2 * n], scratch[2 * n:]

        info := ob.geev(
            .ColMajor,
            job,
            .NoVectors,
            N,
            a,
            lda,
            raw_data(wr),
            raw_data(wi),
            raw_data(vl),
            N,
            nil,
            1,
        )
        err := lapack_error(info, .No_Convergence)
        for j in 0 ..< n {
            w.data[j * w.strides[0]] = complex(wr[j], wi[j])
        }
        if V == nil || err != nil {
            return err
        }

        // A complex pair w[j], w[j+1] = conj(w[j]) shares columns j (real) and j+1 (imaginary)
        ldv := leading_dimension(V^)
        for j := 0; j < n; j += 1 {
            re, row := vl[j * n:][:n], V.data[j * ldv:][:n]
            if wi[j] == 0 {
                for x, i in re {
                    row[i] = complex(x, 0)
                }
                continue
            }
            im, next := vl[(j + 1) * n:][:n], V.data[(j + 1) * ldv:][:n]
            for i in 0 ..< n {
                row[i] = complex(re[i], -im[i])
                next[i] = complex(re[i], im[i])
            }
            j += 1
        }
        return .None
    }
}

// The allocating eig and eigvals differ only in their complex type
@(private)
eig_copy :: proc(
    $C: typeid,
    A: Tensor($T, 2),
    vectors: bool,
    allocator := context.allocator,
) -> (
    w: Tensor(C, 1),
    V: Tensor(C, 2),
    err: LinalgError,
) {
    a := tensor_copy(A)
    defer tensor_destroy(&a)
    w = zeros(C, [1]int{A.shape[0]}, allocator)
    vectors_out: ^Tensor(C, 2)
    if vectors {
        V = zeros(C, A.shape, allocator)
        vectors_out = &V
    }
    return w, V, ieig(&a, &w, vectors_out)
}

@(require_results)
eig_complex :: proc(
    A: Tensor($C, 2),
    allocator := context.allocator,
) -> (
    w: Tensor(C, 1),
    V: Tensor(C, 2),
    err: LinalgError,
) where intrinsics.type_is_complex(C) {
    return eig_copy(C, A, true, allocator)
}

@(require_results)
eig_f32 :: proc(
    A: Tensor(f32, 2),
    allocator := context.allocator,
) -> (
    w: Tensor(complex64, 1),
    V: Tensor(complex64, 2),
    err: LinalgError,
) {
    return eig_copy(complex64, A, true, allocator)
}

@(require_results)
eig_f64 :: proc(
    A: Tensor(f64, 2),
    allocator := context.allocator,
) -> (
    w: Tensor(complex128, 1),
    V: Tensor(complex128, 2),
    err: LinalgError,
) {
    return eig_copy(complex128, A, true, allocator)
}

// Eigenvalues w and eigenvectors as the rows of V, always complex
eig :: proc {
    eig_complex,
    eig_f32,
    eig_f64,
}

@(require_results)
eigvals_complex :: proc(
    A: Tensor($C, 2),
    allocator := context.allocator,
) -> (
    w: Tensor(C, 1),
    err: LinalgError,
) where intrinsics.type_is_complex(C) {
    w, _, err = eig_copy(C, A, false, allocator)
    return w, err
}

@(require_results)
eigvals_f32 :: proc(
    A: Tensor(f32, 2),
    allocator := context.allocator,
) -> (
    w: Tensor(complex64, 1),
    err: LinalgError,
) {
    w, _, err = eig_copy(complex64, A, false, allocator)
    return w, err
}

@(require_results)
eigvals_f64 :: proc(
    A: Tensor(f64, 2),
    allocator := context.allocator,
) -> (
    w: Tensor(complex128, 1),
    err: LinalgError,
) {
    w, _, err = eig_copy(complex128, A, false, allocator)
    return w, err
}

eigvals :: proc {
    eigvals_complex,
    eigvals_f32,
    eigvals_f64,
}
