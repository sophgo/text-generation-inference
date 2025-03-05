import torch
# import torch_tpu


from text_generation_server.utils import (
    weight_files,
    Weights,
)
from text_generation_server.utils.quantization import get_loader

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

model_id = '/data/Llama-2-7b-Chat-GPTQ-dequant'
revision = None
device = torch.device(f"cpu")
dtype = torch.float16
process_group = torch.distributed.group.WORLD

weights_loader = get_loader('gptq', model_id, revision)
filenames = weight_files(model_id, revision=revision, extension=".safetensors")
weights = Weights(
                filenames,
                device,
                dtype,
                process_group=process_group,
                aliases=None,
                weights_loader=weights_loader,
            )

tensor_shape = {}
for t_name in weights.routing.keys():
    weight_tensor = weights.get_tensor(t_name, to_device=False, to_dtype=False)
    # logger.error(f'{t_name}: {weight_tensor.shape=}, {weight_tensor.dtype}')
    # shape = weights.get_shape(t_name)
    tensor_shape[t_name] = {'shape': weight_tensor.shape, 'dtype': str(weight_tensor.dtype)}

with open('Llama-2-7b-Chat-GPTQ-dequant', 'w') as f:
    json.dump(tensor_shape, f, indent=4)
