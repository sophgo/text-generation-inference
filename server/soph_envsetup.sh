#!/bin/bash

set -e
set -o pipefail
trap 'echo "An error occurred. Exiting..."; exit 1;' ERR

TORCH_TPU_TOP=$(pip show torch_tpu | grep Location | cut -d " " -f 2)/torch_tpu/
RUNTIME_TOP="/opt/tpuv7/tpuv7-current"

export LD_LIBRARY_PATH=${TORCH_TPU_TOP}/lib:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=${RUNTIME_TOP}/lib:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=${TPUDNN_TOP}/lib:$LD_LIBRARY_PATH

export TPUDNN_PATH=${TORCH_TPU_TOP}/lib

# cmodel
export TPU_EMULATOR_PATH=${TORCH_TPU_TOP}/lib/sg2260_cmodel_firmware.so
export TPU_KERNEL_MODULE_PATH=${TORCH_TPU_TOP}/lib/sg2260_cmodel_firmware.so

# decice
export TPUKERNEL_FIRMWARE_PATH=${TORCH_TPU_TOP}/lib/sg2260_kernel_module.so


export CMODEL_GLOBAL_MEM_SIZE=68719476736
