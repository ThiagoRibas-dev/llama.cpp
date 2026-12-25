#pragma once

#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>

// A negative-only difference row is still nonzero and must be retained.
inline bool cvector_row_has_nonzero(const ggml_tensor * tensor, int64_t row, float eps) {
    for (int64_t col = 0; col < tensor->ne[0]; ++col) {
        if (std::fabs(ggml_get_f32_nd(tensor, col, row, 0, 0)) > eps) {
            return true;
        }
    }
    return false;
}
