package omat

import "core:fmt"

import "config"

@(disabled = config.DISABLE_BOUNDS_CHECKING)
assert_bound :: #force_inline proc(
    condition: bool,
    message := #caller_expression(condition),
    loc := #caller_location,
) {
    assert(condition, message, loc)
}

@(disabled = config.DISABLE_BOUNDS_CHECKING)
assertf_bound :: #force_inline proc(
    condition: bool,
    format: string,
    args: ..any,
    loc := #caller_location,
) {
    fmt.assertf(condition, format, ..args, loc = loc)
}
