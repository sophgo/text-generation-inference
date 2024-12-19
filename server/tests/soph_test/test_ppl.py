import torch
import torch.nn as nn
import torch.nn.functional as F

import torch_tpu
import ppl
import time
import os
from loguru import logger

torch.manual_seed(1000)
torch.set_printoptions(precision=6)
device = "tpu:0"

def add_const_kernel(output, input, c):
    # load ppl code
    # ppl.pl_extension.load
    # input : 
    #         1. file path(str) - xxx.pl
    #         2. function name(str)
    #         3. chip[ppl.Chip, str, None] - Optional, you can fill in 
    #            ppl.Chip.bm1690 or "bm1690" or None and export CHIP=bm1690 
    #            througn the environment variable
    # output:
    #         Tuple[fn, str]- first is local memory allocate function, 
    #                         second is kernel so path        
    module = ppl.pl_extension.load("add.pl", "add", ppl.Chip.bm1690)
    mem_check_func = module[0]  # mem alloc function
    so_path = module[1]         # kernel so path

    # tiling
    tiling_w = input.numel()
    check_mem_start = time.time_ns()
    ret = -1
    while tiling_w > 1:
        ret = mem_check_func(output, input, c, input.numel(), tiling_w)
        if ret == 0:
            break
        else:
            if ret == ppl.ErrorCode.PplLocalAddrAssignErr:
              tiling_w = tiling_w // 2
              print("local mem not enough, reduce block size")
            elif ret == ppl.ErrorCode.PplL2AddrAssignErr:
              raise RuntimeError("[!Error]:add_const L2 memory not enough\n")
            else:
              raise RuntimeError("[!Error]:ppl compilation failed\n")
    check_mem_end = time.time_ns()
    logger.warning(f'check cost: {(check_mem_end - check_mem_start) / 1000:.1f}')
    if ret != 0:
        raise RuntimeError("[!Error]:add_const tiling failed\n")
    call_start = time.time_ns()

    # call kernel so 
    torch_tpu.CallCppDynLib(so_path, "add", output, input, c, input.numel(), tiling_w)
    call_end = time.time_ns()
    logger.warning(f'call cost: {(call_end - call_start) / 1000:.1f}')

def case1():
    input_origin = torch.rand((1,1,1,1000000), dtype = torch.float)
    input_tpu = input_origin.to(device)

    output_cpu_prims = input_origin + 100.0
    output_tpu_ppl = torch.empty((1,1,1,1000000), dtype = torch.float, device = device)
    add_const_kernel(output_tpu_ppl, input_tpu, 100.0)

    print("input_origin : ",input_origin)

    print("output_cpu_prims : ", output_cpu_prims)
    print("output_tpu_prims : ", output_tpu_ppl.cpu())
    print("delta_prims : ",output_cpu_prims==output_tpu_ppl.cpu())

import ppl
import ppl.language as pl
@torch_tpu.jit
@ppl.jit
def add_kernel(x_ptr,
              y_ptr,
              output_ptr,
              W:pl.constexpr,
              block_w:pl.constexpr):
    N = 1
    C = 1
    H = 1
    core_idx = pl.get_core_index()
    core_num = pl.get_core_num()
    #use pass, can't use return
    if core_idx >= core_num:
      pass

    slice = pl.tiu.cast(W + core_num - 1 // core_num, pl.int32)
    cur_slice = min(slice, (W - slice * core_idx))
    slice_offset = core_idx * slice
    shape = [N, C, H, W]
    x_global = pl.gtensor(shape, pl.GLOBAL, x_ptr)
    y_global = pl.gtensor(shape, pl.GLOBAL, y_ptr)
    o_global = pl.gtensor(shape, pl.GLOBAL, output_ptr)
    mem_shape = [N, C, H, block_w]
    x_tensor = pl.make_tensor(mem_shape, x_ptr.dtype)
    y_tensor = pl.make_tensor(mem_shape, y_ptr.dtype)
    for w_idx in range(0, cur_slice, block_w):
      pl.enable_pipeline()
      tile_w = min(block_w, cur_slice - w_idx)
      x = x_tensor.view([N, C, H, tile_w])
      y = y_tensor.view([N, C, H, tile_w])
      pl.dma.load(x, x_global[:,:,:, slice_offset + w_idx:slice_offset + w_idx + tile_w])
      pl.dma.load(y, y_global[:,:,:, slice_offset + w_idx:slice_offset + w_idx + tile_w])
      out = x + y
      pl.dma.store(o_global[:,:,:, slice_offset + w_idx:slice_offset + w_idx + tile_w], out)

def case2():
    W = 1024
    block_w = 100
    input1 = torch.rand((W), dtype = torch.float, device = device)
    input2 = torch.rand((W), dtype = torch.float, device = device)
    output_ppl = torch.rand((W), dtype = torch.float, device = device)
    # export Chip=bm1690, in order to make ppl compile the kernel with the bm1690 chip
    os.environ["CHIP"] = "bm1690"
    add_kernel[(8,)](input1, input2, output_ppl, W, block_w)

    output_torch = torch.rand((W), dtype = torch.float, device = device)
    output_torch = input1 + input2

    print("output_ppl : ", output_ppl.cpu())
    print("output_torch : ", output_torch.cpu())
    print("delta_prims : ",output_torch.cpu()==output_ppl.cpu())


if __name__ == "__main__":
    case2()