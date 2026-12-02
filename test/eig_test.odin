package test


import "core:testing"

import om ".."

@(test)
linalg_eigh :: proc(t: ^testing.T) {
    n :: 8
    A := random_hpd(complex128, n)
    defer om.tensor_destroy(&A)
    w, V, err := om.eigh(A)
    defer om.tensor_destroy(&w)
    defer om.tensor_destroy(&V)
    testing.expect_value(t, err, om.LinalgError.None)
    for i in 0 ..< n {
        v := row(V, i)
        testing.expect(t, residual(A, v, complex(w.data[i], 0), v) < 1e-10)
        if i > 0 {
            testing.expect(t, w.data[i - 1] <= w.data[i])
        }
    }

    As := random_hpd(f32, n)
    defer om.tensor_destroy(&As)
    ws, Vs, errs := om.eigh(As)
    defer om.tensor_destroy(&ws)
    defer om.tensor_destroy(&Vs)
    testing.expect_value(t, errs, om.LinalgError.None)
    for i in 0 ..< n {
        v := row(Vs, i)
        testing.expect(t, residual(As, v, ws.data[i], v) < 1e-3)
    }

    wv, errv := om.eigvalsh(A)
    defer om.tensor_destroy(&wv)
    testing.expect_value(t, errv, om.LinalgError.None)
    for x, i in wv.data {
        testing.expect(t, abs(x - w.data[i]) < 1e-10)
    }
}

@(test)
linalg_eigh_generalized :: proc(t: ^testing.T) {
    n :: 6
    A := random_hpd(complex128, n)
    defer om.tensor_destroy(&A)
    B := random_hpd(complex128, n)
    defer om.tensor_destroy(&B)
    w, V, err := om.eigh(A, B)
    defer om.tensor_destroy(&w)
    defer om.tensor_destroy(&V)
    testing.expect_value(t, err, om.LinalgError.None)

    for i in 0 ..< n {
        v := om.view_row(V, i)
        Bv := om.dot(B, v)
        defer om.tensor_destroy(&Bv)
        testing.expect(t, residual(A, v.data, complex(w.data[i], 0), Bv.data) < 1e-10)
        // v^H B v = 1
        testing.expect(t, abs(om.dot(v, Bv, conjugate = true) - 1) < 1e-10)
    }

    wv, errv := om.eigvalsh(A, B)
    defer om.tensor_destroy(&wv)
    testing.expect_value(t, errv, om.LinalgError.None)
    for x, i in wv.data {
        testing.expect(t, abs(x - w.data[i]) < 1e-10)
    }
}

@(test)
linalg_eigh_subset :: proc(t: ^testing.T) {
    n :: 10
    A := random_hpd(complex128, n)
    defer om.tensor_destroy(&A)
    wall, _ := om.eigvalsh(A)
    defer om.tensor_destroy(&wall)

    w, V, err := om.eigh(A, first = 2, count = 3)
    defer om.tensor_destroy(&w)
    defer om.tensor_destroy(&V)
    testing.expect_value(t, err, om.LinalgError.None)
    testing.expect_value(t, V.shape, [2]int{3, n})
    for i in 0 ..< 3 {
        testing.expect(t, abs(w.data[i] - wall.data[2 + i]) < 1e-10)
        v := row(V, i)
        testing.expect(t, residual(A, v, complex(w.data[i], 0), v) < 1e-10)
    }

    // top 2 of a real matrix, values only
    As := random_hpd(f64, n)
    defer om.tensor_destroy(&As)
    ws, errs := om.eigvalsh(As, first = n - 2)
    defer om.tensor_destroy(&ws)
    wsall, _ := om.eigvalsh(As)
    defer om.tensor_destroy(&wsall)
    testing.expect_value(t, errs, om.LinalgError.None)
    testing.expect(t, abs(ws.data[1] - wsall.data[n - 1]) < 1e-10)

    // lowest 4 of a generalized problem, as for occupied bands
    B := random_hpd(complex128, n)
    defer om.tensor_destroy(&B)
    wg, Vg, errg := om.eigh(A, B, count = 4)
    defer om.tensor_destroy(&wg)
    defer om.tensor_destroy(&Vg)
    wgall, _ := om.eigvalsh(A, B)
    defer om.tensor_destroy(&wgall)
    testing.expect_value(t, errg, om.LinalgError.None)
    for i in 0 ..< 4 {
        testing.expect(t, abs(wg.data[i] - wgall.data[i]) < 1e-10)
        v := om.view_row(Vg, i)
        Bv := om.dot(B, v)
        defer om.tensor_destroy(&Bv)
        testing.expect(t, residual(A, v.data, complex(wg.data[i], 0), Bv.data) < 1e-10)
        testing.expect(t, abs(om.dot(v, Bv, conjugate = true) - 1) < 1e-10)
    }
}

@(test)
linalg_eig :: proc(t: ^testing.T) {
    n :: 9
    // random real matrices have complex conjugate pairs
    A := om.randn(f64, [2]int{n, n})
    defer om.tensor_destroy(&A)
    w, V, err := om.eig(A)
    defer om.tensor_destroy(&w)
    defer om.tensor_destroy(&V)
    testing.expect_value(t, err, om.LinalgError.None)
    pairs := 0
    for i in 0 ..< n {
        v := row(V, i)
        testing.expectf(t, residual(A, v, w.data[i], v) < 1e-10, "eigenpair %d", i)
        if imag(w.data[i]) != 0 {
            pairs += 1
        }
    }
    testing.expect(t, pairs > 0)

    Ac := om.randn(complex64, [2]int{n, n})
    defer om.tensor_destroy(&Ac)
    wc, Vc, errc := om.eig(Ac)
    defer om.tensor_destroy(&wc)
    defer om.tensor_destroy(&Vc)
    testing.expect_value(t, errc, om.LinalgError.None)
    for i in 0 ..< n {
        v := row(Vc, i)
        testing.expect(t, residual(Ac, v, wc.data[i], v) < 1e-4)
    }

    wv, errv := om.eigvals(A)
    defer om.tensor_destroy(&wv)
    testing.expect_value(t, errv, om.LinalgError.None)
    for x, i in wv.data {
        testing.expect(t, abs(x - w.data[i]) < 1e-10)
    }
}
