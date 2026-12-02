package test

import "core:testing"

import om ".."


check_svd :: proc(t: ^testing.T, A: om.Tensor($T, 2), full: bool) {
    m, n := A.shape[0], A.shape[1]
    k := min(m, n)
    U, s, Vh, err := om.svd(A, full)
    defer om.tensor_destroy(&U)
    defer om.tensor_destroy(&s)
    defer om.tensor_destroy(&Vh)
    testing.expect_value(t, err, om.LinalgError.None)

    for i in 0 ..< m {
        for j in 0 ..< n {
            x: T
            for l in 0 ..< k {
                x += U.data[i * U.shape[1] + l] * T(s.data[l]) * Vh.data[l * n + j]
            }
            testing.expect(t, abs(x - A.data[i * n + j]) < 1e-10)
        }
    }
    for i in 1 ..< k {
        testing.expect(t, s.data[i - 1] >= s.data[i])
    }

    sv, errv := om.svdvals(A)
    defer om.tensor_destroy(&sv)
    testing.expect_value(t, errv, om.LinalgError.None)
    for x, i in sv.data {
        testing.expect(t, abs(x - s.data[i]) < 1e-10)
    }
}

@(test)
linalg_svd :: proc(t: ^testing.T) {
    tall := om.randn(f64, [2]int{7, 4})
    defer om.tensor_destroy(&tall)
    wide := om.randn(complex128, [2]int{3, 5})
    defer om.tensor_destroy(&wide)
    for full in ([]bool{false, true}) {
        check_svd(t, tall, full)
        check_svd(t, wide, full)
    }
}
