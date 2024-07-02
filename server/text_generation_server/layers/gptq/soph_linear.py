import torch
import torch.nn as nn

class QuantLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, active, qweight, qzeros, scales, group_size, weight_bits):
        output = torch.empty((active.shape[0], qweight.shape[0]), dtype = active.dtype, device = qweight.device)
        torch.ops.my_ops.a16_matmul_forward(active,
                                    qweight,
                                    scales,
                                    qzeros,
                                    group_size,
                                    weight_bits,
                                    output)
        return output

class QuantLinear(nn.Module):
    def __init__(self, qweight, qzeros, scales, g_idx, bias, weight_bits, group_size):
        super().__init__()
        self.qweight = qweight
        self.qzeros = qzeros
        self.scales = scales
        self.group_size = group_size
        self.weight_bits = weight_bits

    def forward(self, active):
        return QuantLinearFunction.apply(active,
                                        self.qweight,
                                        self.qzeros,
                                        self.scales,
                                        self.group_size,
                                        self.weight_bits)

