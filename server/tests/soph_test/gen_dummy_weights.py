import json, re
import torch
from safetensors import safe_open
from safetensors.torch import save_file

SHAPE_JSON_FILE = '/data/Llama-2-70b-chat-hf_shape.json'
SAFE_TENSOR_FILE = '/data/Llama-2-70b-chat-hf/model.safetensors'

weights = {}
with open(f'{SHAPE_JSON_FILE}', 'r') as json_file:
    tensor_info = json.load(json_file)
    for t_name in tensor_info.keys():
        mached = re.match(f'^model\.layers\.(\d+)\..*', t_name)
        if (mached and mached.group(1) == '0') or (not mached):
            shape = tensor_info[t_name]['shape']
            dtype = tensor_info[t_name]['dtype']
            print(f'{t_name}: {shape}, {dtype}')
            tensor = torch.empty(tuple(shape), dtype=getattr(torch, dtype.split('.')[-1]))
            weights[t_name] = tensor

save_file(weights, f'{SAFE_TENSOR_FILE}')
