import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import logging
import os
# import sccl
import sys
from text_generation_server.pb import generate_pb2
from text_generation_server.models.flash_causal_lm import FlashCausalLMBatch
from text_generation_server.models import Model, get_model
from text_generation_server.models.flash_llama import FlashLlama
from text_generation_server.models.cache_manager import (
    get_cache_manager,
    set_cache_manager,
    BLOCK_SIZE,
)

seed = 1234
torch.manual_seed(seed)
np.random.seed(seed)

# import soph_config
from loguru import logger

if os.getenv('OMPI_COMM_WORLD_RANK'):
    os.environ['RANK'] = os.getenv('OMPI_COMM_WORLD_RANK', 0)
if os.getenv('OMPI_COMM_WORLD_SIZE'):
    os.environ['WORLD_SIZE'] = os.getenv('OMPI_COMM_WORLD_SIZE', 0)

RANK = int(os.getenv("RANK", "0"))
DECODE_TOKEN_LEN = int(os.getenv("DECODE_TOKEN_LEN", "10"))

# init log
log_file = f'{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}/run_local_{RANK}.log'
if os.path.exists(log_file):
    os.remove(log_file)
logger.add(log_file, level='DEBUG')

def default_llama_model():
        model_id =  '/data/Llama-2-70b-chat-hf'
        revision = None
        quantize = None
        sepculate = None
        dtype = 'float16'
        trust_remote_code = False

        return get_model(
            model_id,
            revision,
            True,
            quantize,
            sepculate,
            dtype,
            trust_remote_code,
        )

def default_pb_parameters():
    return generate_pb2.NextTokenChooserParameters(
        temperature=1.0,
        repetition_penalty=1.0,
        top_k=0,
        top_p=1.0,
        typical_p=1.0,
        do_sample=False,
    )

def default_pb_stop_parameters(max_new_tokens=100):
    return generate_pb2.StoppingCriteriaParameters(stop_sequences=[], max_new_tokens=max_new_tokens)

def defatult_multi_batch_pb(num_request):
    requests = []
    for i in range(num_request):
        requests.append(generate_pb2.Request(id=i,
                                             inputs="What is Deep Learning?",
                                             prefill_logprobs=True,
                                             truncate=32,
                                             parameters=default_pb_parameters(),
                                             stopping_parameters=default_pb_stop_parameters(DECODE_TOKEN_LEN)))

    batch_pb = generate_pb2.Batch(id=1, requests=requests, size=num_request)
    return batch_pb

def test_whole_model(batches=1):
    logger.info('before load model')
    model = default_llama_model()
    logger.info('after load model')
    num_blocks = 2048
    cache_manager = set_cache_manager(
                num_blocks,
                model.num_layers,
                model.num_kv_heads,
                model.head_size,
                model.sliding_window is not None,
                model.dtype,
                model.device,
            )
    logger.info('after set cache')

    batch_pb = defatult_multi_batch_pb(batches)
    next_batch = FlashCausalLMBatch.from_pb(batch_pb, model.tokenizer, model.dtype, model.device)

    generated_text = {}
    print('*' * 30 + '  RESULTS  ' + '*' * 30)
    for i in range(DECODE_TOKEN_LEN):
        os.environ['TOKEN_IDX'] = str(i)
        os.environ['LAYER_IDX'] = '0'
        logger.debug(f"Generating {i}th token...")
        generations, next_batch, (forward_ns, decode_ns) = model.generate_token(next_batch)
        logger.info(f'{generations=}')
        print(f"forward_ns: {forward_ns}, decode_ns: {decode_ns}")
        for generation in generations:
            if i == 0:
                generated_text[generation.request_id] = " ".join(generation.prefill_tokens.texts)
            generated_text[generation.request_id] += generation.tokens.texts[0]
        logger.debug(f"Finish {i}th token.")
        for key in generated_text.keys():
            logger.debug(f"rank: {RANK}, Batch {key}: {generated_text[key]}")

    for key in generated_text.keys():
        print(f"rank: {RANK}, Batch {key}: {generated_text[key]}")

    del cache_manager


if __name__ == '__main__':
    test_whole_model(1)