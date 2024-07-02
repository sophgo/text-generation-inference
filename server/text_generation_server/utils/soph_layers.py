import torch
import torch.distributed

from typing import List

from text_generation_server.utils.layers import TensorParallelColumnLinear, FastLinear, TensorParallelRowLinear
from text_generation_server.utils.layers import FastLinear
from text_generation_server.utils.gptq.soph_linear import QuantLinear

def get_linear(weight, bias, quantize, is_prefill = False):
    if quantize is None or is_prefill == True:
        linear = FastLinear(weight, bias)
    elif quantize == "gptq":
        try:
            qweight, qzeros, scales, g_idx, bits, groupsize, use_exllama = weight
        except Exception:
            raise NotImplementedError(
                f"The passed weight is not `gptq` compatible, loader needs to be updated."
            )
        linear = QuantLinear(
            qweight,
            qzeros,
            scales,
            g_idx,
            bias,
            bits,
            groupsize,
            )
    else:
        raise NotImplementedError(f"Quantization `{quantize}` is not implemented yet.")
    return linear

class SophTensorParallelColumnLinear(TensorParallelColumnLinear):
    @classmethod
    def load_multi(cls, config, prefixes: List[str], weights, bias: bool, dim: int, operation):
        weight = weights.get_multi_weights_col(
            prefixes, quantize=config.quantize, dim=dim, operation=operation
        )
        if bias:
            b = [weights.get_sharded(f"{p}.bias", dim=0) for p in prefixes]
            bias = torch.cat(b, dim=dim)
        else:
            bias = None
        is_prefill = operation['is_prefill']
        linear = get_linear(weight, bias, config.quantize, is_prefill)
        return cls(linear)


class SophTensorParallelRowLinear(TensorParallelRowLinear):
    @classmethod
    def load(cls, config, prefix: str, weights, bias: bool, operation):
        weight = weights.get_multi_weights_row(prefix, quantize=config.quantize, operation=operation)

        if bias and weights.process_group.rank() == 0:
            # Rank is only on the first rank process
            bias = weights.get_tensor(f"{prefix}.bias")
        else:
            bias = None
        return cls(
            get_linear(weight, bias, config.quantize, operation['is_prefill']),
            process_group=weights.process_group,
        )