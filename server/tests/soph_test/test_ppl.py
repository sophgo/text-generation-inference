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
    # Load and compile an extension module.

    # Args:
    #     name (str, required): Module name. (Choose wich kernel_func in .pl should be load)
    #     sources (List[str], required): Source files (eg. ["a.pl", "a_tilling.cpp"])
    #     chip (str, optional): chip_type (eg. ppl.Chip.bm1690)
    #     extra_cflags (List[str], optional): Additional C/C++ flags. (eg. ['-g', '-DDEBUG'])
    #     extra_plflags (List[str], optional): Additional ppl-specific C/C++ flags.
    #     extra_ldflags (List[str], optional): Additional linker flags. (eg. ["-L{lib_path}", "-l{lib_name}"])
    #     extra_include_paths (List[str], optional): Additional include paths. (eg. ["a.h", "b.h"])

    # Returns:
    #     module: The compiled Torch extension module.

    # Example:
    #     ppl.pl_extension.load(
    #         name="add",
    #         sources=["add_dyn_block.pl","add_dyn_block_tiling.cpp"],
    #         chip=ppl.Chip.bm1690,
    #         extra_plflags=['-g', '-DDEBUG'])
    #     )
    module = ppl.pl_extension.load("add_const_mc_f32", ["add.pl", "add_tiling.cpp"], 
                                   ppl.Chip.bm1690, extra_plflags=['-g', '-DDEBUG'])
    module.add_const_f32_torch(output, input, c, 1,1,1,input.numel(), False, 
                               torch_tpu.tpu.current_stream().tpudnn_handle)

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

    # call ppl + cpp cxx kernel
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
