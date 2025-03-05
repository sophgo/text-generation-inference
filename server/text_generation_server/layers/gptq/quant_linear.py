import torch
import torch.nn as nn

class SophQuantLinear(nn.Module):
    def __init__(self, qweight, qzeros, scales, g_idx, bias, weight_bits, group_size):
        super().__init__()
        self.qweight = qweight
        self.qzeros = qzeros
        self.scales = scales
        self.group_size = group_size
        self.weight_bits = weight_bits
        self.bias = bias

    def forward(self, active, **kwargs):
        output = kwargs.get('output', None)
        torch.ops.my_ops.matmul_gptq_forward(
            active,
            self.qweight,
            self.bias,
            self.scales,
            self.scales,
            self.group_size,
            self.weight_bits,
            output,
        )
        return output
