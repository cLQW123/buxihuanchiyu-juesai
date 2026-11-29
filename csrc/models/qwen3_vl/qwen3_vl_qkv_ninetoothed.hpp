#pragma once

#include "../../layers/ninetoothed_bf16_linear.hpp"

namespace infinilm::models::qwen3_vl {

inline infinicore::Tensor ninetoothed_qkv(
    const infinicore::Tensor &input, const infinicore::Tensor &weight) {
    using namespace infinilm::layers::ninetoothed_bf16;
    return linear<qkv>(input, weight);
}

} // namespace infinilm::models::qwen3_vl
