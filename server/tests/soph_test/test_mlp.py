import torch
import torch_tpu

from text_generation_server.utils import (
    weight_files,
    Weights,
    initialize_torch_distributed_sophon
)
from loguru import logger

model_id = '/data/Llama-2-70b-chat-hf'
revision = None
device = torch.device(f"tpu:0")
# device = torch.device('cuda:0')
dtype = torch.float16
# process_group = torch.distributed.group.WORLD
process_group, rank, world_size, chip_map = initialize_torch_distributed_sophon()

filenames = weight_files(model_id, revision=revision, extension=".safetensors")
weights = Weights(filenames, device, dtype, process_group=process_group)


up_weight = weights.get_sharded('model.layers.79.mlp.up_proj.weight', dim=0).transpose(0,1).contiguous()
gate_weight = weights.get_sharded('model.layers.79.mlp.gate_proj.weight', dim=0).transpose(0,1).contiguous()
down_weight = weights.get_sharded('model.layers.79.mlp.down_proj.weight', dim=0).transpose(0,1).contiguous()

hidden_states = torch.load('/workspace/dumped_tensors/6/tpu/7888_6_79_SophLlamaMLP_input.pth', map_location='cpu')
print(hidden_states)
hidden_states = hidden_states[0].to(device)

print(hidden_states.shape)
print(up_weight.shape)
print(gate_weight.shape)
print(down_weight.shape)

def func(hidden, w_up, w_gate, w_down):
    up_res = torch.matmul(hidden, w_up)
    gate_tmp = torch.matmul(hidden, w_gate)
    gate_res = gate_tmp * torch.sigmoid(gate_tmp)
    up_gate_res = up_res * gate_res
    down_res = torch.matmul(up_gate_res, w_down)
    return down_res

def func_soph(hidden, w_up, w_gate, w_down):
    output = torch.empty_like(hidden)
    torch.ops.my_ops.llama_mlp_forward(hidden, w_up, w_gate, w_down, None, None, None, None, None, None, output, False)
    return output

def parallel_func(hidden, w_up, w_gate, w_down):
    slice = w_up.shape[1] // 8
    res = [None] * 8
    for i in range(8):
        w_up_p = w_up[:,slice*i:slice*(i+1)]
        w_gate_p = w_gate[:,slice*i:slice*(i+1)]
        w_down_p = w_down[slice*i:slice*(i+1)]
        w_up_p = w_up_p.contiguous()
        w_gate_p = w_gate_p.contiguous()
        w_down_p = w_down_p.contiguous()
        res[i] = func_soph(hidden, w_up_p, w_gate_p, w_down_p)
    return res
#     res_out = sum(res)
#     return res_out

res = parallel_func(hidden_states, up_weight, gate_weight, down_weight)

real = [torch.load(f'/workspace/dumped_tensors/others/{i}/tpu/6_79_mlp_output.pth', map_location='cpu') for i in range(8)]

for i in range(8):
    logger.error(f'=================== {i} ====================')
    logger.error(f'tpu: {res[i].cpu()}')
    logger.error(f'real: {real[i]}')

# print(res.shape)
# print(res.cpu())
