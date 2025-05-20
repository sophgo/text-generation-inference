#include <stdexcept>
#include "add.h"

#ifdef __cplusplus
extern "C" {
#endif

int add_const_tiling(gaddr_t ptr_dst, gaddr_t ptr_src, float rhs, int N, int C, int H, int W, 
                     int relu) {
  int ret = -1;
  int core_num = 8;
  int block_w =  W;
  while (block_w > 1) {
    int core_num = (W + block_w - 1) / block_w;
    ret = add_const_mc_f32(ptr_dst, ptr_src, rhs, N, C, H, W, block_w, core_num, relu);
    if (ret == 0) {
      break;
    } else if (ret == PplLocalAddrAssignErr) {
      block_w = block_w / 2;
      continue;
    } else if (ret == PplL2AddrAssignErr) {
      throw std::runtime_error("[!Error]:L2 memory not enough\n");
    } else {
      throw std::runtime_error("[!Error]:ppl compilation failed\n");
    }
  }
  return ret;
}

#ifdef __cplusplus
}
#endif

int add_const_f32_torch(torch::Tensor &ptr_res, torch::Tensor &ptr_inp, 
                        float rhs, int N, int C, int H, int W, 
                        int relu, uint64_t handle_t) {
  tpudnnHandle_t handle = tpudnnGetHandle(handle_t);
  tpudnnTensor_t res = TPUGenerateTpudnnTensor(handle, ptr_res);
  tpudnnTensor_t inp = TPUGenerateTpudnnTensor(handle, ptr_inp);
  return add_const_tiling((gaddr_t)res.addr, (gaddr_t)inp.addr, rhs, N, C, H, W, 
                          relu);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("add_const_f32_torch", &add_const_f32_torch,
        py::arg("ptr_res"),
        py::arg("ptr_inp"),
        py::arg("rhs"),
        py::arg("N"),
        py::arg("C"),
        py::arg("H"),
        py::arg("W"),
        py::arg("relu"),
        py::arg("handle_t") = 0,
        "add_const_f32_torch");
}
