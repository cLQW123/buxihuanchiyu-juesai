#pragma once

#include <infinicore/context/context.hpp>
#include <infinicore/tensor.hpp>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace infinilm::models::minimax_h3::adaln {

// ABI of the launcher emitted by NineToothed's CUDA-compatible AOT compiler.
struct TensorArgument {
    void *data;
    const uint64_t *shape;
    const int64_t *strides;
};

using Launch = int (*)(void *, TensorArgument, TensorArgument, TensorArgument,
                      TensorArgument, TensorArgument);

inline bool enabled(const infinicore::Tensor &input, const infinicore::Tensor &indices) {
    const char *mode = std::getenv("SGCUP_H3_OPTIMIZATIONS");
    return mode && std::string_view(mode) == "1"
        && input->device().getType() == infinicore::Device::Type::HYGON
        && input->dtype() == infinicore::DataType::BF16
        && indices->dtype() == infinicore::DataType::I64;
}

template <size_t Rank>
class Argument {
public:
    explicit Argument(infinicore::Tensor tensor) : tensor_(std::move(tensor)) {
        for (size_t dim = 0; dim < Rank; ++dim) {
            shape_[dim] = tensor_->size(dim);
            strides_[dim] = tensor_->stride(dim);
        }
    }

    TensorArgument get() { return {tensor_->data(), shape_.data(), strides_.data()}; }

private:
    infinicore::Tensor tensor_;
    std::array<uint64_t, Rank> shape_;
    std::array<int64_t, Rank> strides_;
};

inline Launch load(const std::string &name) {
    const char *directory = std::getenv("SGCUP_H3_ADALN_KERNEL_DIR");
    if (!directory) {
        throw std::runtime_error("SGCUP_H3_ADALN_KERNEL_DIR is required for fused H3 AdaLN");
    }
    const auto path = std::string(directory) + "/" + name + ".so";
    // The runtime keeps this library loaded while kernels can be in flight.
    void *library = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!library) {
        throw std::runtime_error(dlerror());
    }
    auto launch = reinterpret_cast<Launch>(dlsym(library, ("launch_" + name).c_str()));
    if (!launch) {
        throw std::runtime_error(dlerror());
    }
    return launch;
}

inline infinicore::Tensor run(const infinicore::Tensor &input, const infinicore::Tensor &indices,
                             const infinicore::Tensor &first, const infinicore::Tensor &second,
                             bool residual) {
    auto output = infinicore::Tensor::empty(input->shape(), input->dtype(), input->device());
    if (output->numel() == 0) {
        return output;
    }
    infinicore::context::setDevice(input->device());
    auto stream = infinicore::context::getStream();
    Argument<2> out(output->squeeze(0));
    Argument<2> x(input->squeeze(0));
    Argument<1> rows(indices);
    Argument<2> a(residual ? first->squeeze(0) : first);
    Argument<2> b(second);
    int status;
    if (residual) {
        static const auto launch = load("minimax_h3_gated_residual_bf16");
        status = launch(stream, out.get(), x.get(), a.get(), rows.get(), b.get());
    } else {
        static const auto launch = load("minimax_h3_adaln_bf16");
        status = launch(stream, out.get(), x.get(), rows.get(), a.get(), b.get());
    }
    if (status != 0) {
        throw std::runtime_error("NineToothed H3 AdaLN launch failed: " + std::to_string(status));
    }
    return output;
}

} // namespace infinilm::models::minimax_h3::adaln
