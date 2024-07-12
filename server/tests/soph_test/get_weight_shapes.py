import torch
# import torch_tpu


from text_generation_server.utils import (
    weight_files,
    Weights,
)

import time
from loguru import logger
import json

def timing_decorator(func):
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        execution_time = end_time - start_time
        logger.warning(f"Function '{func.__name__}' executed in {execution_time:.4f} seconds")
        return result
    return wrapper

model_id = '/data/llama-2-7b-chat-hf'
revision = None
device = torch.device(f"cpu")
dtype = torch.float16
process_group = torch.distributed.group.WORLD

filenames = weight_files(model_id, revision=revision, extension=".safetensors")
weights = Weights(filenames, device, dtype, process_group=process_group)

tensor_shape = {}
for t_name in weights.routing.keys():
    shape = weights.get_shape(t_name)
    tensor_shape[t_name] = shape

with open('weight_cfg/llama-2-7b-chat-hf.cfg', 'w') as f:
    json.dump(tensor_shape, f, indent=4)
