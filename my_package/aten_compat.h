#pragma once

#include <ATen/ATen.h>

#ifdef DAIN_LEGACY_ATEN
#define DAIN_DISPATCH_TYPE(tensor) ((tensor).type())
#else
#define DAIN_DISPATCH_TYPE(tensor) ((tensor).scalar_type())
#endif

template <typename T>
inline T* dain_data_ptr(const at::Tensor& tensor) {
#ifdef DAIN_LEGACY_ATEN
    return tensor.data<T>();
#else
    return tensor.data_ptr<T>();
#endif
}
