#include <stdexcept>
#include "embedding.h"

int embedding_kernel_torch(uint64_t handle_t, torch::Tensor &ptr_output,
                           torch::Tensor &ptr_param, torch::Tensor &ptr_index,
                           int outer_num, int inner_num, int select_num, 
                           int index_num, int const_val) {
  tpudnnHandle_t handle = tpudnnGetHandle(handle_t);
  tpudnnTensor_t output = TPUGenerateTpudnnTensor(handle, ptr_output);
  tpudnnTensor_t param = TPUGenerateTpudnnTensor(handle, ptr_param);
  tpudnnTensor_t index = TPUGenerateTpudnnTensor(handle, ptr_index);
  return embedding_kernel((gaddr_t)output.addr, (gaddr_t)param.addr, (gaddr_t)index.addr, 
                            outer_num, inner_num, select_num, index_num, const_val);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("embedding_kernel_torch", &embedding_kernel_torch, "embedding_kernel_torch");
}