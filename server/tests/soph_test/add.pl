#include "ppl.h"
using namespace ppl;

__KERNEL__ void add(fp32 *ptr_res, fp32 *ptr_inp, float c, int W,
                    const int block_w) {
  const int N = 1;
  const int C = 1;
  const int H = 1;

  dim4 block_shape = {N, C, H, block_w};
  auto in_tensor = tensor<fp32>(block_shape);
  auto res = tensor<fp32>(block_shape);

  dim4 in_shape = {N, C, H, W};
  auto in_gtensor = gtensor<fp32>(in_shape, GLOBAL, ptr_inp);
  auto res_gtensor = gtensor<fp32>(in_shape, GLOBAL, ptr_res);

  for (int w_idx = 0; w_idx < W; w_idx += block_w) {
    enable_pipeline();
    int tile_w = min(block_w, W - w_idx);
    dim4 cur_shape = {N, C, H, tile_w};
    auto cur_tensor = in_tensor.view(cur_shape);
    auto cur_res = res.view(cur_shape);

    dim4 offset = {0, 0, 0, w_idx};
    dma::load(cur_tensor, in_gtensor.sub_view(cur_shape, offset));
    tiu::fadd(cur_res, cur_tensor, c);
    dma::store(res_gtensor.sub_view(cur_shape, offset), cur_res);
  }
}

__TEST__ void add_dyn_block() {
  const int N = 1;
  const int C = 64;
  const int H = 1;
  int W = 4096; // 760;
  int block_w = 128;
  float c = 1.0;
  dim4 shape = {N, C, H, W};
  fp32 *res = rand<fp32>(&shape);
  fp32 *inp = rand<fp32>(&shape, -32.21f, 32.32f);
  add(res, inp, c, W, block_w);
}