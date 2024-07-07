import torch
import torch_tpu


from text_generation_server.utils import (
    weight_files,
    Weights,
)

import time
from loguru import logger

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
device = torch.device(f"tpu:0")
dtype = torch.float16
process_group = torch.distributed.group.WORLD

filenames = weight_files(model_id, revision=revision, extension=".safetensors")
weights = Weights(filenames, device, dtype, process_group=process_group)

prefixes = ['model.layers.0.self_attn.q_proj', 'model.layers.0.self_attn.k_proj', 'model.layers.0.self_attn.v_proj']

@timing_decorator
def load_multi():
    w = [weights.get_tensor(f"{p}.weight") for p in prefixes]
    torch.cat(w, dim=0)

load_multi()
