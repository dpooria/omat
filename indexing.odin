package omat

unravel_index_col_major :: proc(idx: int, shape: [$N]int) -> (indices: [N]int) {
    assert_bound(0 <= idx && idx < size_of_shape(shape), "unravel_index: size out of bound")
    idx := idx
    for s, d in shape {
        indices[d] = idx % s
        idx /= s
    }
    return indices
}

unravel_index :: #force_inline proc(idx: int, shape: [$N]int) -> (indices: [N]int) {
    assert_bound(0 <= idx && idx < size_of_shape(shape), "unravel_index: size out of bound")
    idx := idx

    for dim := N - 1; dim >= 0; dim -= 1 {
        indices[dim] = idx % shape[dim]
        idx /= shape[dim]
    }

    return indices
}

ravel_multi_index_slice :: proc(indices: []int, shape: [$N]int) -> (idx: int) {
    assert_bound(len(indices) == N, "ravel_multi_index: not enough indices")
    for i in 0 ..< N {
        assert_bound(
            0 <= indices[i] && indices[i] < shape[i],
            "ravel_multi_index: index out of bound",
        )
        idx = idx * shape[i] + indices[i]
    }
    return idx
}

ravel_multi_index_arr :: proc(indices: [$N]int, shape: [N]int) -> (idx: int) {
    for i in 0 ..< N {
        assertf_bound(
            0 <= indices[i] && indices[i] < shape[i],
            "ravel_multi_index: index out of range. axis %v: %v not in [0, %v)",
            i,
            indices[i],
            shape[i],
        )
        idx = idx * shape[i] + indices[i]
    }
    return idx
}

ravel_multi_index :: proc {
    ravel_multi_index_arr,
    ravel_multi_index_slice,
}

at_indices_arr :: #force_inline proc(t: Tensor($T, $N), indices: [N]int) -> ^T {
    for i, d in indices {
        assertf_bound(
            0 <= i && i < t.shape[d],
            "at: index out of range. axis %v: %v < 0 || %v >= %v",
            d,
            i,
            i,
            t.shape[d],
        )
    }
    return &t.data[offset_of_index(indices, t.strides)]
}

at_indices_int :: #force_inline proc(t: Tensor($T, $N), indices: ..int) -> ^T {
    assert_bound(len(indices) == N, "at: one index per axis")
    index: [N]int
    copy(index[:], indices)
    return at_indices_arr(t, index)
}

// explicit 1-5 dimensional variants to avoid copy to array overhead of the sliced version
at_indices_1 :: #force_inline proc(t: Tensor($T, 1), i: int) -> ^T {
    return at_indices_arr(t, {i})
}

at_indices_2 :: #force_inline proc(t: Tensor($T, 2), i, j: int) -> ^T {
    return at_indices_arr(t, {i, j})
}

at_indices_3 :: #force_inline proc(t: Tensor($T, 3), i, j, k: int) -> ^T {
    return at_indices_arr(t, {i, j, k})
}

at_indices_4 :: #force_inline proc(t: Tensor($T, 4), i, j, k, l: int) -> ^T {
    return at_indices_arr(t, {i, j, k, l})
}

at_indices_5 :: #force_inline proc(t: Tensor($T, 5), i, j, k, l, m: int) -> ^T {
    return at_indices_arr(t, {i, j, k, l, m})
}

at :: proc {
    at_indices_1,
    at_indices_2,
    at_indices_3,
    at_indices_4,
    at_indices_5,
    at_indices_int,
    at_indices_arr,
}

atv_indices_arr :: #force_inline proc(t: Tensor($T, $N), indices: [N]int) -> T {
    return at_indices_arr(t, indices)^
}

atv_indices_int :: #force_inline proc(t: Tensor($T, $N), indices: ..int) -> T {
    return at_indices_int(t, ..indices)^
}

// explicit 1-5 dimensional variants to avoid the copy-to-array overhead of the sliced version
atv_indices_1 :: #force_inline proc(t: Tensor($T, 1), i: int) -> T {
    return at_indices_arr(t, {i})^
}

atv_indices_2 :: #force_inline proc(t: Tensor($T, 2), i, j: int) -> T {
    return at_indices_arr(t, {i, j})^
}

atv_indices_3 :: #force_inline proc(t: Tensor($T, 3), i, j, k: int) -> T {
    return at_indices_arr(t, {i, j, k})^
}

atv_indices_4 :: #force_inline proc(t: Tensor($T, 4), i, j, k, l: int) -> T {
    return at_indices_arr(t, {i, j, k, l})^
}

atv_indices_5 :: #force_inline proc(t: Tensor($T, 5), i, j, k, l, m: int) -> T {
    return at_indices_arr(t, {i, j, k, l, m})^
}

atv :: proc {
    atv_indices_1,
    atv_indices_2,
    atv_indices_3,
    atv_indices_4,
    atv_indices_5,
    atv_indices_int,
    atv_indices_arr,
}

// row-major strides of a contiguous tensor of this shape
strides :: proc(shape: [$N]int) -> [N]int {
    strides: [N]int
    step := 1
    for dim := N - 1; dim >= 0; dim -= 1 {
        strides[dim] = step
        step *= shape[dim]
    }
    return strides
}


// A contiguous copy of t with a new shape of the same size, elements in row-major order
@(require_results)
reshape :: proc(
    t: Tensor($T, $N),
    shape: [$M]int,
    allocator := context.allocator,
) -> Tensor(T, M) {
    assert_bound(size_of_shape(shape) == size_of_shape(t.shape), "reshape: sizes differ")
    res := zeros(T, shape, allocator)
    // res's memory seen in t's shape, so one strided pass copies in row-major order
    as_t := Tensor(T, N) {
        data     = res.data,
        shape    = t.shape,
        strides  = strides(t.shape),
        borrowed = true,
    }
    assign(as_t, t)
    return res
}

// The same tensor under a new shape, sharing the data and its ownership: destroy one of the two.
// Needs contiguous data; reshape copies any view.
ireshape :: proc(t: Tensor($T, $N), shape: [$M]int) -> Tensor(T, M) {
    assert_bound(size_of_shape(shape) == size_of_shape(t.shape), "ireshape: sizes differ")
    assert_contiguous(t)
    return Tensor(T, M) {
        allocator = t.allocator,
        data = t.data,
        shape = shape,
        strides = strides(shape),
        borrowed = t.borrowed,
    }
}

@(private = "file")
grid_offset :: #force_inline proc(grid: Tensor($T, $N), flat: int, contiguous: bool) -> int {
    if contiguous {
        return flat
    }
    return offset_of_index(unravel_index(flat, grid.shape), grid.strides)
}

// dst[i] = src[index[i]]
gather_into :: proc(dst: Tensor($T, 1), src: Tensor(T, $N), index: []int) -> Tensor(T, 1) {
    assert_bound(dst.shape[0] == len(index), "gather: one index per dst")
    contiguous := is_contiguous(src)
    step := dst.strides[0]
    for flat, g in index {
        dst.data[g * step] = src.data[grid_offset(src, flat, contiguous)]
    }
    return dst
}

@(require_results)
gather :: proc(src: Tensor($T, $N), index: []int, allocator := context.allocator) -> Tensor(T, 1) {
    res := zeros(T, [1]int{len(index)}, allocator)
    gather_into(res, src, index)
    return res
}

// dst[index[g]] = src[g], other elements untouched (zero the dst first for a fresh transform)
scatter :: proc(dst: Tensor($T, $N), src: Tensor(T, 1), index: []int) -> Tensor(T, N) {
    assert_bound(src.shape[0] == len(index), "scatter: one index per src")
    contiguous := is_contiguous(dst)
    step := src.strides[0]
    for flat, g in index {
        dst.data[grid_offset(dst, flat, contiguous)] = src.data[g * step]
    }
    return dst
}

// dst[index[g]] += src[g]; repeated indices accumulate
scatter_add :: proc(dst: Tensor($T, $N), src: Tensor(T, 1), index: []int) -> Tensor(T, N) {
    assert_bound(src.shape[0] == len(index), "scatter_add: one index per src")
    contiguous := is_contiguous(dst)
    step := src.strides[0]
    for flat, g in index {
        dst.data[grid_offset(dst, flat, contiguous)] += src.data[g * step]
    }
    return dst
}
