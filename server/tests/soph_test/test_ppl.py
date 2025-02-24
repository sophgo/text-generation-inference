import torch
import torch.nn as nn
import torch.nn.functional as F

import torch_tpu
import ppl
import time
import os
from loguru import logger
import ppl.language as pl

torch.manual_seed(1000)
torch.set_printoptions(precision=6)
device = "tpu:0"

def add_cxx_kernel(output, input, c):
    # load ppl code
    # ppl.pl_extension.load
    # input : 
    #         1. file path(str) - xxx.pl
    #         2. function name(str)
    #         3. chip[ppl.Chip, str, None] - Optional, you can fill in 
    #            ppl.Chip.bm1690 or "bm1690" or None and export CHIP=bm1690 
    #            througn the environment variable
    # output:
    #         Tuple[fn, str]- first: is local memory allocate function, 
    #                         second: is kernel so path        
    # module = ppl.pl_extension.load("add.pl", "add_const_f32", ppl.Chip.bm1690)
    module = ppl.pl_extension.load("add.pl", "add_const_f32")
    mem_check_func = module[0]  # mem alloc function
    so_path = module[1]         # kernel so path

    # tiling
    tiling_w = input.numel()
    ret = -1
    while tiling_w > 1:
        ret = mem_check_func(output, input, c, 1, 1, 1, input.numel(), tiling_w, False)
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
    if ret != 0:
        raise RuntimeError("[!Error]:add_const tiling failed\n")

    # call kernel so 
    torch_tpu.CallCppDynLib(so_path, "add_const_f32", output, input, c, 1,1,1,input.numel(), tiling_w, False)

def align_up(v, align):
    return (v + align - 1) & ~align

def tiling(fn, ptr_output, ptr_input, rhs, N, C, H, W, block_w, relu):
    while block_w > 0:
        ret = fn(ptr_output, ptr_input, rhs, N, C, H, W, block_w, relu)
        if ret.errorCode == 0:
            print("block_w:%d" % block_w)
            return ret
        else:
            block_w = align_up(block_w // 2, 32)
    raise RuntimeError("[!Error]: add_const_fp tiling failed")

@torch_tpu.jit
# @ppl.jit(tiling=tiling, debug=True)
@ppl.jit(tiling=tiling)
def add_python_kernel(ptr_output, ptr_input, rhs, N, C, H, W,
                        block_w: pl.constexpr, relu: pl.constexpr):

    # reshape src [N, C, H, W] -> [1, c_slice, 1, w_slice]
    # c_slice <= LANE_NUM
    total_length = N * C * H * W
    c_slice = 1
    for i in range(2, pl.LANE_NUM()):
        if total_length % i == 0:
            c_slice = i
    w_slice = total_length // c_slice

    block_c = pl.LANE_NUM()

    # global tensor shape
    src_shape = [1, c_slice, 1, w_slice]
    # local tensor block shape
    src_block_shape = [1, block_c, 1, block_w]

    in_gtensor = pl.gtensor(src_shape, pl.GLOBAL, ptr_input)
    out_gtensor = pl.gtensor(src_shape, pl.GLOBAL, ptr_output)

    for idx_c in range(0, c_slice, block_c):
        cur_c = min(block_c, c_slice - idx_c)
        for idx_w in range(0, w_slice, block_w):
            pl.enable_pipeline()
            cur_w = min(block_w, w_slice - idx_w)

            # local tensor real shape
            src_real_shape = [1, cur_c, 1, cur_w]
            src = pl.make_tensor(src_block_shape, ptr_input.dtype,
                                 src_real_shape)
            offset = [0, idx_c, 0, idx_w]
            pl.dma.load(src, in_gtensor.sub_view(src_real_shape, offset))
            out =  src + rhs
            if relu:
                pl.tiu.max(out, out, 0.0)
            pl.dma.store(out_gtensor.sub_view(src_real_shape, offset), out)


def case():
    W = 1024
    block_w = 1024 
    c = 1.0
    input = torch.rand((W), dtype = torch.float, device = device)
    output_ppl_cxx = torch.empty((W), dtype = torch.float, device = device)
    output_ppl_python = torch.empty((W), dtype = torch.float, device = device)
    # export Chip=bm1690, in order to make ppl compile the kernel with the bm1690 chip
    # os.environ["CHIP"] = "bm1690"

    # call ppl cxx kernel
    add_cxx_kernel(output_ppl_cxx, input, c)
    # call ppl python kernel
    add_python_kernel[(1,)](output_ppl_python, input, c, 1, 1, 1, W, block_w, False)

    output_torch = input + c

    # print("input : ", input.cpu())
    # print("output_ppl_cxx : ", output_ppl_cxx.cpu())
    # print("output_ppl_python : ", output_ppl_python.cpu())
    # print("output_torch : ", output_torch.cpu())
    print("delta_prims [ppl_cxx vs torch]: ",output_torch.cpu() == output_ppl_cxx.cpu())
    print("delta_prims [ppl_python vs torch]: ",output_torch.cpu() == output_ppl_python.cpu())


if __name__ == "__main__":
    case()
