import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed
import logging
from PIL import Image
import os
import base64
# import sccl
import sys
os.environ["USE_PREFIX_CACHING"] = "true"
from text_generation_server.models.vlm_causal_lm import VlmCausalLMBatch
from text_generation_server.pb import generate_pb2
from text_generation_server.models import Model, get_model
from text_generation_server.models.globals import set_adapter_to_index
from text_generation_server.utils.adapter import AdapterParameters
from transformers import AutoProcessor
import soph_config
from loguru import logger

RANK = int(os.environ.get("OMPI_COMM_WORLD_RANK", "0"))
WORLD_SIZE = int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1"))
os.environ["MASTER_ADDR"] = "127.0.0.1"
os.environ["MASTER_PORT"] = "6000"

log_file = f"{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}/run_local_{RANK}.log"
if os.path.exists(log_file):
    os.remove(log_file)
logger.add(log_file, level=soph_config.SLOG_LEVEL)

DECODE_TOKEN_LEN = soph_config.DECODE_TOKEN_LEN

def get_pic():
    with open("/data/test_pic/cow_beach.png", "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read())
    return f"data:image/png;base64,{encoded_string.decode('utf-8')}"


def default_llava_model(quantize):
    model_id = "/data/llava-v1.6-vicuna-7b"
    model = get_model(
        model_id=model_id,
        lora_adapter_ids=[],
        revision=None,
        sharded=False,
        quantize=None,
        speculate=None,
        dtype="float16",
        trust_remote_code=False,
        max_input_tokens=1024,
    )
    set_adapter_to_index({})
    return model


def default_pb_parameters():
    return generate_pb2.NextTokenChooserParameters(
        temperature=1.0,
        repetition_penalty=1.0,
        top_k=0,
        top_p=1.0,
        typical_p=1.0,
        do_sample=False,
    )


def default_pb_stop_parameters(max_new_tokens=20):
    return generate_pb2.StoppingCriteriaParameters(
        stop_sequences=[], max_new_tokens=max_new_tokens
    )


def defatult_multi_batch_pb(num_request):
    image_instance = generate_pb2.Image()
    image_path = "images/chicken_on_money.png"
    image_instance.data = open(image_path, "rb").read()
    image_instance.mimetype = "image/jpeg"

    with open(image_path, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read())
    img_example = f"data:image/png;base64,{encoded_string.decode('utf-8')}"
    question = "What is shown in this image?"
    #prompt = "USER: <image>\nWhat is shown in this image? ASSISTANT:\n" #input_ids shape = [2948]
    #prompt = f"User:![]({img_example})What is shown in this image?" #input_ids shape = [459535]

    img_chunk = generate_pb2.InputChunk(image=image_instance)
    txt_chunk = generate_pb2.InputChunk(text=question)
    #prepare request to generate a batch
    requests = []
    for i in range(num_request):
        requests.append(
            generate_pb2.Request(
                id=i,
                inputs=question,
                input_chunks=generate_pb2.Input(
                    chunks=[txt_chunk, img_chunk]
                ),
                prefill_logprobs=True,
                #truncate=32,
                parameters=default_pb_parameters(),
                stopping_parameters=default_pb_stop_parameters(DECODE_TOKEN_LEN),
            )
        )
    batch_pb = generate_pb2.Batch(id=1, requests=requests, size=num_request)
    return batch_pb


def test_whole_model(batches=1, quantize=None):
    model = default_llava_model(quantize)
    num_blocks = 1024
    cache_manager = model.init_kv_cache(
        num_blocks,
        model.num_layers,
        model.num_kv_heads,
        model.head_size,
        model.dtype,
        model.device,
    )
    batch_pb = defatult_multi_batch_pb(batches)
    #next_batch = VlmCausalLMBatch.from_pb(
    #    batch_pb, model.tokenizer, model.dtype, model.device
    #)
    next_batch = VlmCausalLMBatch.from_pb_processor(
        batch_pb, model.tokenizer, model.processor, model.model.config, model.dtype, model.device
    )
    #next_batch = IdeficsCausalLMBatch.from_pb_processor(
    #    batch_pb, model.tokenizer, model.processor, model.model.config, model.dtype, model.device
    #)
    generated_text = {}
    #logger.debug(f"***next_batch.input_ids.shape: {next_batch.input_ids.shape}")
    for i in range(DECODE_TOKEN_LEN):
        os.environ['TOKEN_IDX'] = str(i)
        #generations, next_batch, timings = self.model.generate_token(batch)
        generations, next_batch, (forward_ns, decode_ns) = model.generate_token(
            next_batch
        )
        for generation in generations:
            if i == 0:
                """
                generated_text[generation.request_id] = " ".join(
                    generation.prefill_tokens.texts
                )
                """
                #exclude the image token in output
                filtered_text = [token for token in generation.prefill_tokens.texts if token != "<image>"]
                generated_text[generation.request_id] = " ".join(filtered_text)
            generated_text[generation.request_id] += generation.tokens.texts[0]
        #logger.info(f"generation: {generations}")

    for key in generated_text.keys():
        logger.info(f"rank: {RANK}, Batch {key}: {generated_text[key]}")

    del cache_manager

if __name__ == "__main__":
    test_whole_model(1)