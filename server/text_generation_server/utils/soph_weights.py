import os
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from safetensors import safe_open, SafetensorError
import torch
from loguru import logger
from huggingface_hub import hf_hub_download
import json
from text_generation_server.utils.log import log_once


from text_generation_server.utils.weights import Weights

class SophWeights(Weights):
    def get_partial_sharded(self, tensor_name: str, dim: int, to_device=True, operation = None):
        filename, tensor_name = self.get_filename(tensor_name)
        f = self._get_handle(filename)
        slice_ = f.get_slice(tensor_name)
        world_size = self.process_group.size()
        rank = self.process_group.rank()

        size = slice_.get_shape()[dim]
        block_size = (size + world_size - 1) // world_size
        start = rank * block_size
        stop = (rank + 1) * block_size

        if dim == 0:
            tensor = slice_[start:stop]
        elif dim == 1:
            tensor = slice_[:, start:stop]
        else:
            raise NotImplementedError("Let's make that generic when needed")
        if operation is not None:
            tensor = operation(tensor)
        # Special case for gptq which shouldn't convert
        # u4 which are disguised as int32
        if tensor.dtype not in [torch.int32, torch.uint8]:
            tensor = tensor.to(dtype=self.dtype)
        if to_device:
            tensor = tensor.to(device=self.device)
        return tensor

    def get_sharded(self, tensor_name: str, dim: int, to_device=True, operation=None):
        filename, tensor_name = self.get_filename(tensor_name)
        f = self._get_handle(filename)
        slice_ = f.get_slice(tensor_name)
        world_size = self.process_group.size()
        size = slice_.get_shape()[dim]
        assert (
            size % world_size == 0
        ), f"The choosen size {size} is not compatible with sharding on {world_size} shards"
        return self.get_partial_sharded(tensor_name, dim, to_device=to_device, operation=operation)

    def get_tensor(self, tensor_name: str, to_device=True, operation=None):
        filename, tensor_name = self.get_filename(tensor_name)
        f = self._get_handle(filename)
        tensor = f.get_tensor(tensor_name)
        # Special case for gptq which shouldn't convert
        # u4 which are disguised as int32
        if (operation):
            tensor = operation(tensor)
        if tensor.dtype not in [torch.int32, torch.int64, torch.uint8]:
            tensor = tensor.to(dtype=self.dtype)
        if to_device:
            tensor = tensor.to(device=self.device)
        return tensor

    def get_multi_weights_col(self, prefixes: List[str], quantize: str, dim: int, operation):
        if quantize in ["gptq"]:
            try:
                is_prefill=operation['is_prefill']
            except RuntimeError:
                raise RuntimeError(
                    "The operation parameter must be given and needs to specify whether it is the prefill or decode"
                )

            if is_prefill == True:
                #convert to fp16
                try:
                    qweight = torch.cat(
                        [self.get_sharded(f"{p}.qweight", dim=1, to_device=False) for p in prefixes], dim=1
                    )
                except RuntimeError:
                    raise RuntimeError(
                        f"Cannot load `{quantize}` weight, make sure the model is already quantized"
                    )

                qzeros = torch.cat(
                    [self.get_sharded(f"{p}.qzeros", dim=1, to_device=False) for p in prefixes], dim=1
                )
                scales = torch.cat(
                    [self.get_sharded(f"{p}.scales", dim=1, to_device=False) for p in prefixes], dim=1
                )

                bits, groupsize, desc_act, quant_method = self._get_gptq_params()

                from text_generation_server.utils.layers import HAS_EXLLAMA
                use_exllama = (
                    bits == 4 and HAS_EXLLAMA and quantize == "gptq" and not desc_act
                )

                if quantize == "gptq" and quant_method == "gptq":
                    w = [self.get_tensor(f"{p}.g_idx", to_device=False) for p in prefixes]
                    for w2 in w[1:]:
                        torch.testing.assert_close(w2, w[0])
                    g_idx = w[0]
                else:
                    g_idx = None

                #do dequant
                weight = self.dequant(qweight, qzeros, scales, bits, groupsize).t().to(self.device)
            else:
                #do weight/scale/zp_reorder according to operation
                try:
                    qweight = torch.cat(
                        [self.get_sharded(f"{p}.qweight", dim=1, operation=operation['weight_scales']) for p in prefixes], dim=0
                    )
                except RuntimeError:
                    raise RuntimeError(
                        f"Cannot load `{quantize}` weight, make sure the model is already quantized"
                    )

                qzeros = torch.cat(
                    [self.get_sharded(f"{p}.qzeros", dim=1, to_device=False, operation=operation['zeros']) for p in prefixes], dim=0
                )
                scales = torch.cat(
                    [self.get_sharded(f"{p}.scales", dim=1, to_device=False, operation=operation['weight_scales']) for p in prefixes], dim=0
                )
                scales = torch.cat((scales,qzeros),axis=-1).to(self.device)
                qzeros = qzeros.to(self.device)

                bits, groupsize, desc_act, quant_method = self._get_gptq_params()

                from text_generation_server.utils.layers import HAS_EXLLAMA

                use_exllama = (
                    bits == 4 and HAS_EXLLAMA and quantize == "gptq" and not desc_act
                )

                if quantize == "gptq" and quant_method == "gptq":
                    w = [self.get_tensor(f"{p}.g_idx") for p in prefixes]
                    for w2 in w[1:]:
                        torch.testing.assert_close(w2.cpu(), w[0].cpu())
                    g_idx = w[0]
                else:
                    g_idx = None
                weight = (qweight, qzeros, scales, g_idx, bits, groupsize, use_exllama)

        else:
            w = [self.get_sharded(f"{p}.weight", dim=0) for p in prefixes]
            weight = torch.cat(w, dim=dim)
        return weight

    def get_multi_weights_row(self, prefix: str, quantize: str, operation=None):
        if quantize == "gptq":
            use_exllama = True
            bits, groupsize, desc_act, quant_method = self._get_gptq_params()

            if bits != 4:
                use_exllama = False

            if desc_act:
                log_once(logger.warning, "Disabling exllama because desc_act=True")
                use_exllama = False

            try:
                is_prefill=operation['is_prefill']
            except RuntimeError:
                raise RuntimeError(
                    "The operation parameter must be given and needs to specify whether it is the prefill or decode"
                )

            if is_prefill == True:
                #convert to fp16
                try:
                    qweight = self.get_sharded(f"{prefix}.qweight", dim=0, to_device=False)
                except RuntimeError:
                    raise RuntimeError(
                        "Cannot load `gptq` weight, make sure the model is already quantized, or quantize it with `text-generation-server quantize ORIGINAL_MODEL_ID NEW_MODEL_ID`"
                    )

                if quant_method == "gptq":
                    g_idx = self.get_sharded(f"{prefix}.g_idx", to_device=False, dim=0)

                from text_generation_server.utils.layers import HAS_EXLLAMA, CAN_EXLLAMA

                if use_exllama:
                    if not HAS_EXLLAMA:
                        if CAN_EXLLAMA:
                            log_once(
                                logger.warning,
                                "Exllama GPTQ cuda kernels (which are faster) could have been used, but are not currently installed, try using BUILD_EXTENSIONS=True",
                            )
                        use_exllama = False
                    else:
                        log_once(logger.info, f"Using exllama kernels v{HAS_EXLLAMA}")
                if use_exllama and groupsize != -1:
                    qzeros = self.get_sharded(f"{prefix}.qzeros", to_device=False, dim=0)
                    scales = self.get_sharded(f"{prefix}.scales", to_device=False, dim=0)
                else:
                    qzeros = self.get_tensor(f"{prefix}.qzeros", to_device=False)
                    scales = self.get_tensor(f"{prefix}.scales", to_device=False)

                if use_exllama and g_idx is not None:
                    g_idx = g_idx - g_idx[0]

                #do dequant
                weight = self.dequant(qweight, qzeros, scales, bits, groupsize).t().to(self.device)
            else:
                try:
                    qweight = self.get_sharded(f"{prefix}.qweight", dim=0, operation=operation['weight_scales'])
                except RuntimeError:
                    raise RuntimeError(
                        "Cannot load `gptq` weight, make sure the model is already quantized, or quantize it with `text-generation-server quantize ORIGINAL_MODEL_ID NEW_MODEL_ID`"
                    )

                if quant_method == "gptq":
                    g_idx = self.get_sharded(f"{prefix}.g_idx", dim=0)

                if self.process_group.size() > 1:
                    if g_idx is not None:
                        if (
                            not torch.equal(
                                g_idx.cpu(),
                                torch.tensor(
                                    [i // groupsize for i in range(g_idx.shape[0])],
                                    dtype=torch.int32,
                                ),
                            )
                            and not (g_idx == 0).all()
                        ):
                            # Exllama implementation does not support row tensor parallelism with act-order, as
                            # it would require to reorder input activations that are split unto several GPUs
                            use_exllama = False

                from text_generation_server.utils.layers import HAS_EXLLAMA, CAN_EXLLAMA

                if use_exllama:
                    if not HAS_EXLLAMA:
                        if CAN_EXLLAMA:
                            log_once(
                                logger.warning,
                                "Exllama GPTQ cuda kernels (which are faster) could have been used, but are not currently installed, try using BUILD_EXTENSIONS=True",
                            )
                        use_exllama = False
                    else:
                        log_once(logger.info, f"Using exllama kernels v{HAS_EXLLAMA}")
                if use_exllama and groupsize != -1:
                    qzeros = self.get_sharded(f"{prefix}.qzeros", dim=0)
                    scales = self.get_sharded(f"{prefix}.scales", dim=0)
                else:
                    qzeros = self.get_tensor(f"{prefix}.qzeros", to_device=False, operation=operation['zeros'])
                    scales = self.get_tensor(f"{prefix}.scales", to_device=False, operation=operation['weight_scales'])
                    scales = torch.cat((scales,qzeros),axis=-1).to(self.device)
                    qzeros = qzeros.to(self.device)
                if use_exllama and g_idx is not None:
                    g_idx = g_idx - g_idx[0]

                weight = (qweight, qzeros, scales, g_idx, bits, groupsize, use_exllama)
        else:
            weight = self.get_sharded(f"{prefix}.weight", dim=1)
        return weight


    def dequant(self, qweight, qzeros, scales, bits, groupsize):
        #split weight
        i = 0
        row_ = 0
        weight_split = torch.empty((qweight.shape[0]*(32//bits), qweight.shape[1]), dtype=torch.uint8)
        while row_ < qweight.shape[0]:
            for j in range(i, i + (32 // bits)):
                weight_split[j, :] = (qweight[row_, :] >> bits * (j - i)) & 0xF
            i += 32 // bits
            row_ += 1
        # split zeros
        i = 0
        col_ = 0
        zeros_split = torch.empty((qzeros.shape[0], qzeros.shape[1] *(32//bits)), dtype=torch.uint8)
        while col_ < qzeros.shape[1]:
            for j in range(i, i + (32 // bits)):
                zeros_split[:, j] = (qzeros[:, col_] >> bits * (j - i)) & 0xF
            i += 32 // bits
            col_ += 1
        # z = z + 1
        zeros_split = zeros_split +1
        # w = w - z
        zeros = torch.empty((zeros_split.shape[0]*groupsize, zeros_split.shape[1]), dtype=torch.int8)
        for i in range(zeros_split.shape[0]):
            zeros[i*groupsize:(i+1)*groupsize,:] = zeros_split[i,:]
        dequant_weight = weight_split - zeros
        # dequant_weigth = w * s
        scale = torch.empty((scales.shape[0] * groupsize, scales.shape[1]), dtype=self.dtype)
        for i in range(scales.shape[0]):
            scale[i*groupsize:(i+1)*groupsize, :] = scales[i,:]
        dequant_weight = dequant_weight * scale
        return dequant_weight