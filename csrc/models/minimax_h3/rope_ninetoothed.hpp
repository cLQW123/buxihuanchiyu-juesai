#pragma once

#include <infinicore/context/context.hpp>
#include <infinicore/tensor.hpp>

#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace infinilm::models::minimax_h3::h3_rope {

inline bool enabled(const infinicore::Tensor &query, const infinicore::Tensor &positions,
                    const infinicore::Tensor &cache) {
    const char *mode = std::getenv("SGCUP_H3_ROUNDED_ROPE");
    // The Hygon AOT launch flattens the 16-token by 2-head tiles into a single grid.
    const auto tile_rows = (query->size(1) + 15) / 16;
    const auto tile_heads = (query->size(2) + 1) / 2;
    return mode && std::string_view(mode) == "1"
        && query->device().getType() == infinicore::Device::Type::HYGON
        && query->dtype() == infinicore::DataType::BF16 && query->size(3) == 128
        && cache->dtype() == infinicore::DataType::BF16 && cache->size(1) == 96
        && positions->ndim() == 1 && positions->dtype() == infinicore::DataType::I64
        && positions->size(0) == query->size(1)
        && tile_heads != 0 && tile_rows <= 65535 / tile_heads;
}

inline std::pair<infinicore::Tensor, infinicore::Tensor>
apply(const infinicore::Tensor &query, const infinicore::Tensor &key,
      const infinicore::Tensor &positions, const infinicore::Tensor &cache) {
    struct TensorArgument {
        const void *data;
        const uint64_t *shape;
        const int64_t *strides;
    };
    using Launch = int (*)(void *, TensorArgument, TensorArgument, TensorArgument,
                           TensorArgument, TensorArgument, TensorArgument, TensorArgument);
    static const auto launch = [] {
        const char *directory = std::getenv("SGCUP_H3_ROPE_KERNEL_DIR");
        if (!directory) {
            throw std::runtime_error("SGCUP_H3_ROPE_KERNEL_DIR is required for NineToothed H3 RoPE");
        }
        const auto path = std::string(directory) + "/minimax_h3_apply_rope_bf16.so";
        void *library = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!library) {
            throw std::runtime_error(dlerror());
        }
        auto entry = reinterpret_cast<Launch>(dlsym(library, "launch_minimax_h3_apply_rope_bf16"));
        if (!entry) {
            throw std::runtime_error(dlerror());
        }
        return entry;
    }();

    auto query_out = infinicore::Tensor::empty(query->shape(), query->dtype(), query->device());
    auto key_out = infinicore::Tensor::empty(key->shape(), key->dtype(), key->device());
    if (query_out->numel() == 0) {
        return {query_out, key_out};
    }
    auto argument = [](const infinicore::Tensor &tensor) -> TensorArgument {
        return {tensor->data(), tensor->shape().data(), tensor->strides().data()};
    };
    int64_t rows = cache->size(0);
    infinicore::context::setDevice(query->device());
    const auto status = launch(infinicore::context::getStream(), argument(query_out), argument(key_out),
                               argument(query), argument(key), argument(positions), argument(cache),
                               {&rows, nullptr, nullptr});
    if (status != 0) {
        throw std::runtime_error("NineToothed H3 RoPE launch failed: " + std::to_string(status));
    }
    return {query_out, key_out};
}

} // namespace infinilm::models::minimax_h3::h3_rope
