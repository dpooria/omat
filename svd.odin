package omat

import "base:builtin"
import "base:intrinsics"

import ob "openblas"

// svd: A = U diag(s) Vh with s descending, for A of shape (m, n) and k = min(m, n)
// see linalg.odin for the conventions

// Destroys A. U and Vh are both nil (singular values only), (m, k) and (k, n) for the reduced
// decomposition, or (m, m) and (n, n) for the full one.
isvd :: proc(
    A: ^Tensor($T, 2),
    s: ^Tensor(intrinsics.type_elem_type(T), 1),
    U, Vh: ^Tensor(T, 2),
) -> LinalgError {
    assert_contiguous(s^) // gesdd writes it
    m, n := A.shape[0], A.shape[1]
    k := builtin.min(m, n)
    assertf_bound(s.shape[0] == k, "svd: s must have length min(m, n); %v != %v", s.shape[0], k)
    assert((U == nil) == (Vh == nil), "svd: pass both U and Vh or neither")

    job := ob.JobSVD.None
    u, vt: [^]T
    ldu, ldvt := n, 1
    if U != nil {
        full := U.shape == {m, m} && Vh.shape == {n, n}
        assertf_bound(
            full || (U.shape == {m, k} && Vh.shape == {k, n}),
            "svd: bad U or Vh shape %v(U) != %v || %v(Vh) != %v",
            U.shape,
            [2]int{m, k},
            Vh.shape,
            [2]int{k, n},
        )
        job = .All if full else .Economy
        u, vt = raw_data(Vh.data), raw_data(U.data)
        ldu, ldvt = leading_dimension(Vh^), leading_dimension(U^)
    }

    // LAPACK sees A^T = conj(Vh)^T diag(s) U^T, so its U is our Vh and its Vt our U
    info := ob.gesdd(
        .ColMajor,
        job,
        ob.blasint(n),
        ob.blasint(m),
        raw_data(A.data),
        ob.blasint(leading_dimension(A^)),
        raw_data(s.data),
        u,
        ob.blasint(builtin.max(ldu, 1)),
        vt,
        ob.blasint(ldvt),
    )
    return lapack_error(info, .No_Convergence)
}

// Reduced U (m, k), s, Vh (k, n) by default; full = true gives square U and Vh.
@(require_results)
svd :: proc(
    A: Tensor($T, 2),
    full := false,
    allocator := context.allocator,
) -> (
    U: Tensor(T, 2),
    s: Tensor(intrinsics.type_elem_type(T), 1),
    Vh: Tensor(T, 2),
    err: LinalgError,
) {
    m, n := A.shape[0], A.shape[1]
    k := builtin.min(m, n)
    a := tensor_copy(A)
    defer tensor_destroy(&a)
    U = zeros(T, [2]int{m, m if full else k}, allocator)
    s = zeros(intrinsics.type_elem_type(T), [1]int{k}, allocator)
    Vh = zeros(T, [2]int{n if full else k, n}, allocator)
    err = isvd(&a, &s, &U, &Vh)
    return U, s, Vh, err
}

@(require_results)
svdvals :: proc(
    A: Tensor($T, 2),
    allocator := context.allocator,
) -> (
    Tensor(intrinsics.type_elem_type(T), 1),
    LinalgError,
) {
    k := builtin.min(A.shape[0], A.shape[1])
    a := tensor_copy(A)
    defer tensor_destroy(&a)
    s := zeros(intrinsics.type_elem_type(T), [1]int{k}, allocator)
    err := isvd(&a, &s, nil, nil)
    return s, err
}
