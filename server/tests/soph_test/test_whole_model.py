import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed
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

import soph_config
from loguru import logger

RANK = int(os.environ.get("OMPI_COMM_WORLD_RANK", '0'))
WORLD_SIZE = int(os.environ.get("OMPI_COMM_WORLD_SIZE", '1'))
os.environ['MASTER_ADDR'] = '127.0.0.1'
os.environ['MASTER_PORT'] = '6000'

log_file = f'{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}/run_local_{RANK}.log'
if os.path.exists(log_file):
    os.remove(log_file)
logger.add(log_file, level='DEBUG')

DECODE_TOKEN_LEN = 200
import soph_config
if soph_config.TENSOR_DUMP:
    DECODE_TOKEN_LEN = 2

def default_llama_model(quantize):
        if quantize == 'gptq':
            model_id =  '/data/Llama-2-7b-Chat-GPTQ'
        else:
            model_id =  '/data/llama-2-7b-chat-hf'
        quantize = quantize
        revision = None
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
    # for i in range(num_request):
    requests.append(generate_pb2.Request(id=0,
                                            inputs="What is Deep Learning?",
                                            prefill_logprobs=True,
                                            truncate=32,
                                            parameters=default_pb_parameters(),
                                            stopping_parameters=default_pb_stop_parameters(DECODE_TOKEN_LEN)))
    # requests.append(generate_pb2.Request(id=1,
    #                                         inputs="What is TPU?",
    #                                         prefill_logprobs=True,
    #                                         truncate=32,
    #                                         parameters=default_pb_parameters(),
    #                                         stopping_parameters=default_pb_stop_parameters(DECODE_TOKEN_LEN)))
    # requests.append(generate_pb2.Request(id=0,
    #                                         inputs="Consider a scenario where an autonomous vehicle must make an ethical decision between two unavoidable outcomes: saving the passengers inside the vehicle or protecting pedestrians. Discuss how a large language model (LLM) could be integrated into the vehicle's decision-making system to assist with ethical considerations. What are the potential benefits and limitations of relying on an LLM for such critical decisions?",
    #                                         prefill_logprobs=True,
    #                                         truncate=320,
    #                                         parameters=default_pb_parameters(),
    #                                         stopping_parameters=default_pb_stop_parameters(DECODE_TOKEN_LEN)))


    batch_pb = generate_pb2.Batch(id=1, requests=requests, size=num_request)
    return batch_pb

def test_whole_model(batches=1, quantize=None):
    model = default_llama_model(quantize)
    # num_blocks = batches * 2
    num_blocks = 4096
    cache_manager = set_cache_manager(
                num_blocks,
                model.num_layers,
                model.num_kv_heads,
                model.head_size,
                model.sliding_window is not None,
                model.dtype,
                model.device,
            )

    batch_pb = defatult_multi_batch_pb(batches)
    next_batch = FlashCausalLMBatch.from_pb(batch_pb, model.tokenizer, model.dtype, model.device)

    generated_text = {}
    logger.info('*' * 30 + '  RESULTS  ' + '*' * 30)
    for i in range(DECODE_TOKEN_LEN):
        generations, next_batch, (forward_ns, decode_ns) = model.generate_token(next_batch)
        logger.info(f"forward_ns: {forward_ns}, decode_ns: {decode_ns}")
        for generation in generations:
            if i == 0:
                generated_text[generation.request_id] = " ".join(generation.prefill_tokens.texts)
            generated_text[generation.request_id] += generation.tokens.texts[0]
            logger.info(f'generation: {generation}')

    for key in generated_text.keys():
        logger.info(f"rank: {RANK}, Batch {key}: {generated_text[key]}")

    del cache_manager


if __name__ == '__main__':
    test_whole_model(1)
    # test_whole_model(1, quantize='gptq')#test w4a16