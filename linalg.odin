package omat

import "base:builtin"
import "base:intrinsics"
import "core:math"

import ob "openblas"

// The following conventions are used for the
// linalg associated files: triangular.odin, solve.odin, eig.odin, and svd.odin
// Vectors are rows: eigenvectors come back as the rows of V (V[i] belongs to w[i]) and solve
// treats every row of B as one right-hand side.
// The i-procedures overwrite their inputs and allocate only workspace, for reuse in loops; the
// others work on copies and return new tensors, allocated even when they report an error.
// Wrong shapes are assertions; LinalgError reports what depends on the numbers.

LinalgError :: enum u8 {
    None,
    Singular, // solve, inv
    Not_Positive_Definite, // cholesky, Positive_Definite matrices, the B of generalized eigh
    No_Convergence, // eig, eigh, svd, lstsq
}

// Hermitian positive definite matrices are solved and inverted through Cholesky, half the work of LU.
MatrixKind :: enum u8 {
    General,
    Positive_Definite, // Hermitian positive definite
    Detect, // Positive_Definite if A is Hermitian and Cholesky succeeds, else General
}

// info < 0 -> bad argument or a failed allocation; info > 0 -> routine's own numerical failure
lapack_error :: proc(info: ob.blasint, failure: LinalgError) -> LinalgError {
    assert(info >= 0, "LAPACK: invalid argument or out of memory")
    if info > 0 {
        return failure
    }
    return .None
}

// solve, inv, cholesky

// Cholesky-factors A as LAPACK sees it (conj(A) = U^H U, where U read row-major is our L) if kind
// allows. With Detect, A is left unchanged when it turns out not to be positive definite.
@(private)
try_cholesky :: proc(A: Tensor($T, 2), kind: MatrixKind) -> (factored: bool, err: LinalgError) {
    n := A.shape[0]
    N, lda := ob.blasint(n), ob.blasint(leading_dimension(A))
    diagonal_step := A.strides[0] + A.strides[1]
    switch kind {
    case .General:
        return false, .None
    case .Positive_Definite:
        info := ob.potrf(.ColMajor, .Upper, N, raw_data(A.data), lda)
        return info == 0, lapack_error(info, .Not_Positive_Definite)
    case .Detect:
        if !is_hermitian(A) {
            return false, .None
        }
        diagonal := make([]T, n)
        defer delete(diagonal)
        for i in 0 ..< n {
            diagonal[i] = A.data[i * diagonal_step]
        }
        info := ob.potrf(.ColMajor, .Upper, N, raw_data(A.data), lda)
        if lapack_error(info, .Not_Positive_Definite) == .None {
            return true, .None
        }
        // potrf overwrote the diagonal and our lower triangle; the upper one still holds A
        for i in 0 ..< n {
            A.data[i * diagonal_step] = diagonal[i]
        }
        fill_hermitian(A, from = .Upper)
    }
    return false, .None
}

// Replaces A with its inverse. Prefer solve when the inverse is only multiplied with vectors.
iinv :: proc(A: Tensor($T, 2), kind := MatrixKind.General) -> LinalgError {
    assert_bound(is_square(A), "inv: A must be square")
    n := A.shape[0]
    N, lda := ob.blasint(n), ob.blasint(leading_dimension(A))
    a := raw_data(A.data)

    factored, err := try_cholesky(A, kind)
    if err != nil {
        return err
    }
    if factored {
        // inv(conj(A)) lands in LAPACK's upper triangle, which read row-major is inv(A)'s lower one
        err = lapack_error(ob.potri(.ColMajor, .Upper, N, a, lda), .Singular)
        fill_hermitian(A, from = .Lower)
        return err
    }

    // inv(A^T) = inv(A)^T, so inverting what LAPACK sees gives inv(A) in our layout
    ipiv := make([]ob.blasint, n)
    defer delete(ipiv)
    err = lapack_error(ob.getrf(.ColMajor, N, N, a, lda, raw_data(ipiv)), .Singular)
    if err != nil {
        return err
    }
    return lapack_error(ob.getri(.ColMajor, N, a, lda, raw_data(ipiv)), .Singular)
}

@(require_results)
inv :: proc(
    A: Tensor($T, 2),
    kind := MatrixKind.General,
    allocator := context.allocator,
) -> (
    Tensor(T, 2),
    LinalgError,
) {
    Ainv := tensor_copy(A, allocator)
    err := iinv(Ainv, kind)
    return Ainv, err
}

// Replaces a Hermitian positive definite A with the lower triangular L of A = L L^H.
icholesky :: proc(A: Tensor($T, 2)) -> LinalgError {
    assert_bound(is_square(A), "cholesky: A must be square")
    N, lda := ob.blasint(A.shape[0]), ob.blasint(leading_dimension(A))
    // LAPACK sees conj(A) and factors it as U^H U; U read row-major is L
    info := ob.potrf(.ColMajor, .Upper, N, raw_data(A.data), lda)
    itril(A)
    return lapack_error(info, .Not_Positive_Definite)
}

@(require_results)
cholesky :: proc(A: Tensor($T, 2), allocator := context.allocator) -> (Tensor(T, 2), LinalgError) {
    L := tensor_copy(A, allocator)
    err := icholesky(L)
    return L, err
}

// braket, overlap orthonormalization

// C[i, j] = <a_i|b_j> = sum_g conj(a[i, g]) b[j, g] for the rows of A and B, into C
// herk does it when A and B are the same tensor.
bbraket :: proc(A, B: Tensor($T, 2), C: Tensor(T, 2)) -> Tensor(T, 2) {
    assertf_bound(
        A.shape[1] == B.shape[1],
        "braket: rows of A and B differ in length %v(A) != %v(B)",
        A.shape[1],
        B.shape[1],
    )
    assertf_bound(
        C.shape == {A.shape[0], B.shape[0]},
        "braket: C must have shape (rows of A, rows of B); %v(C) != {%v(A), %v(B)}",
        C.shape,
        A.shape[0],
        B.shape[0],
    )
    same := raw_data(A.data) == raw_data(B.data) && A.shape == B.shape && A.strides == B.strides
    if same {
        // <a_i|a_j> = conj((A A^H)[i, j])
        bdot_mm(A, A, C, .NoTrans, .ConjTrans)
        iconjugate(C)
        return C
    }
    bdot_mm(A, B, C, .ConjNoTrans, .Trans)
    return C
}

@(require_results)
braket :: proc(A, B: Tensor($T, 2), allocator := context.allocator) -> Tensor(T, 2) {
    C := zeros(T, [2]int{A.shape[0], B.shape[0]}, allocator)
    bbraket(A, B, C)
    return C
}

// Makes the rows of psi orthonormal in the metric S, <psi_i|S|psi_j> = delta_ij, given the rows
// of Spsi = S psi, which are transformed alike: Cholesky orthonormalization.
// Pass psi twice for S = 1 (then it is a Cholesky QR).
// Rows keep the Gram-Schmidt order. Not_Positive_Definite when the rows are linearly dependent.
iorthonormalize_overlap :: proc(psi, Spsi: Tensor($T, 2)) -> LinalgError {
    assertf_bound(
        psi.shape == Spsi.shape,
        "orthonormalize_overlap: psi and S psi differ in shape; %v != %v",
        psi.shape,
        Spsi.shape,
    )
    k := psi.shape[0]
    // M = psi (S psi)^H = conj(O) with O the overlap matrix; with M = L L^H, L^-1 psi is orthonormal
    M := zeros(T, [2]int{k, k})
    defer tensor_destroy(&M)
    bdot_mm(psi, Spsi, M, ob.Transpose.NoTrans, ob.Transpose.ConjTrans)
    err := icholesky(M)
    if err != nil {
        return err
    }
    K, N := ob.blasint(k), ob.blasint(psi.shape[1])
    targets := [2]Tensor(T, 2){psi, Spsi}
    for target, i in targets {
        if i == 1 && raw_data(Spsi.data) == raw_data(psi.data) {
            break
        }
        ob.trsm(
            .RowMajor,
            .Left,
            .Lower,
            .NoTrans,
            .NonUnit,
            K,
            N,
            T(1),
            raw_data(M.data),
            K,
            raw_data(target.data),
            ob.blasint(leading_dimension(target)),
        )
    }
    return .None
}

// orthonormalize

// Replaces the rows of psi (nrows <= ncols of them) with an orthonormal basis of their span, so that row
// i combines only rows 0 ..< i + 1, as in Gram-Schmidt but with Householder stability.
iorthonormalize :: proc(psi: Tensor($T, 2)) -> Tensor(T, 2) {
    nrows, ncols := psi.shape[0], psi.shape[1]
    assertf_bound(
        nrows <= ncols,
        "orthonormalize: more rows than their length; %v > %v",
        nrows,
        ncols,
    )
    tau := make([]T, nrows)
    defer delete(tau)

    // LAPACK sees psi^T = Q R and builds Q in place, whose columns are our rows
    a, K, N := raw_data(psi.data), ob.blasint(nrows), ob.blasint(ncols)
    lda := ob.blasint(leading_dimension(psi))
    info := ob.geqrf(.ColMajor, N, K, a, lda, raw_data(tau))
    assert(info == 0, "orthonormalize: invalid argument")
    info = ob.ungqr(.ColMajor, N, K, K, a, lda, raw_data(tau))
    assert(info == 0, "orthonormalize: invalid argument")
    return psi
}

@(require_results)
orthonormalize :: proc(psi: Tensor($T, 2), allocator := context.allocator) -> Tensor(T, 2) {
    Q := tensor_copy(psi, allocator)
    iorthonormalize(Q)
    return Q
}

// lstsq, pinv: rank-deficient and non-square systems through the SVD.
// Singular values below rcond * s_max count as zero; rcond < 0 means max(m, n) * epsilon, as in numpy.

// x minimizing |A x - b| for b a vector or every row of B, the smallest such x when A is rank
// deficient.
@(require_results)
lstsq :: proc(
    A: Tensor($T, 2),
    B: Tensor(T, $M),
    rcond := -1.0,
    allocator := context.allocator,
) -> (
    X: Tensor(T, M),
    rank: int,
    err: LinalgError,
) where M == 1 ||
    M == 2 {
    R :: intrinsics.type_elem_type(T)
    m, n := A.shape[0], A.shape[1]
    assertf_bound(
        B.shape[M - 1] == m,
        "lstsq: rows of B must have the length of the rows of A; %v != %v",
        B.shape[M - 1],
        m,
    )
    nrhs := 1 when M == 1 else B.shape[0]
    rcond := rcond
    if rcond < 0 {
        rcond = f64(builtin.max(m, n)) * epsilon(T)
    }

    // gelsd has no transpose option, so it gets A transposed, and room for x in every b
    a := zeros(T, [2]int{n, m})
    defer tensor_destroy(&a)
    assign(transpose_view(a), A)
    ldb := builtin.max(m, n)
    b := zeros(T, [2]int{nrhs, ldb})
    defer tensor_destroy(&b)
    when M == 1 {
        assign(view(view_row(b, 0), {0}, {m}), B)
    } else {
        assign(view(b, {0, 0}, {nrhs, m}), B)
    }
    s := zeros(R, [1]int{builtin.min(m, n)})
    defer tensor_destroy(&s)

    found_rank: ob.blasint
    info := ob.gelsd(
        .ColMajor,
        ob.blasint(m),
        ob.blasint(n),
        ob.blasint(nrhs),
        raw_data(a.data),
        ob.blasint(m),
        raw_data(b.data),
        ob.blasint(ldb),
        raw_data(s.data),
        R(rcond),
        &found_rank,
    )

    shape := B.shape
    shape[M - 1] = n
    X = zeros(T, shape, allocator)
    when M == 1 {
        assign(X, view(view_row(b, 0), {0}, {n}))
    } else {
        assign(X, view(b, {0, 0}, {nrhs, n}))
    }
    return X, int(found_rank), lapack_error(info, .No_Convergence)
}

// Moore-Penrose pseudo-inverse.
@(require_results)
pinv :: proc(
    A: Tensor($T, 2),
    rcond := -1.0,
    allocator := context.allocator,
) -> (
    Tensor(T, 2),
    LinalgError,
) {
    m, n := A.shape[0], A.shape[1]
    rcond := rcond
    if rcond < 0 {
        rcond = f64(builtin.max(m, n)) * epsilon(T)
    }
    U, s, Vh, err := svd(A)
    defer tensor_destroy(&U)
    defer tensor_destroy(&s)
    defer tensor_destroy(&Vh)

    // P = Vh^H diag(1/s) U^H, dropping the small s
    k := s.shape[0]
    cutoff := 0.0
    if k > 0 {
        cutoff = rcond * f64(s.data[0])
    }
    Y := zeros(T, [2]int{k, m})
    defer tensor_destroy(&Y)
    for l in 0 ..< k {
        if f64(s.data[l]) <= cutoff {
            continue
        }
        for j in 0 ..< m {
            Y.data[l * m + j] = conjugate(U.data[j * k + l]) / T(s.data[l])
        }
    }
    return dot_mm_default(Vh, Y, .ConjTrans, .NoTrans, allocator), err
}

// det, slogdet, norm, trace

// det(A) = sign * exp(logabsdet) without overflow; |sign| = 1, or
// sign = 0 and logabsdet = -inf for singular A.
@(require_results)
slogdet :: proc(A: Tensor($T, 2)) -> (sign: T, logabsdet: intrinsics.type_elem_type(T)) {
    R :: intrinsics.type_elem_type(T)
    assert_bound(is_square(A), "slogdet: A must be square")
    n := A.shape[0]
    N := ob.blasint(n)
    lu := tensor_copy(A)
    defer tensor_destroy(&lu)
    ipiv := make([]ob.blasint, n)
    defer delete(ipiv)

    // det(A^T) = det(A)
    info := ob.getrf(.ColMajor, N, N, raw_data(lu.data), N, raw_data(ipiv))
    if lapack_error(info, .Singular) == .Singular {
        return 0, R(math.inf_f64(-1))
    }

    sign = 1
    for i in 0 ..< n {
        d := lu.data[i * n + i]
        a := builtin.abs(d)
        logabsdet += math.ln(a)
        sign *= d / T(a)
        if ipiv[i] != ob.blasint(i + 1) {
            sign = -sign
        }
    }
    return sign, logabsdet
}

@(require_results)
det :: proc(A: Tensor($T, 2)) -> T {
    sign, logabsdet := slogdet(A)
    return sign * T(math.exp(logabsdet))
}

// 2-norm of the flattened tensor: Euclidean for vectors, Frobenius for matrices
norm :: proc(t: Tensor($T, $N)) -> intrinsics.type_elem_type(T) {
    l := plan_loop(t.shape, t.strides)
    step := ob.blasint(loop_step(l, t.strides))
    total: intrinsics.type_elem_type(T)
    for r in 0 ..< l.rows {
        row := raw_data(t.data[row_offset(l, r, t.strides):])
        row_norm: intrinsics.type_elem_type(T)
        if step == 0 {
            // A broadcast row repeats one element.
            row_norm = ob.nrm2(1, row, 1) * math.sqrt(intrinsics.type_elem_type(T)(l.n))
        } else {
            row_norm = ob.nrm2(ob.blasint(l.n), row, step)
        }
        if l.rows == 1 {
            return row_norm
        }
        total = math.hypot(total, row_norm)
    }
    return total
}

