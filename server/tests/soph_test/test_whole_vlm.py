import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed
import logging
from PIL import Image
import os, time
import numpy as np
import base64
# import sccl
import sys
import torch_tpu
import argparse
import math
os.environ["USE_PREFIX_CACHING"] = "true"
from text_generation_server.models.vlm_causal_lm import VlmCausalLMBatch
from text_generation_server.pb import generate_pb2
from text_generation_server.models import Model, get_model
from text_generation_server.models.globals import set_adapter_to_index, BLOCK_SIZE
from text_generation_server.utils.adapter import AdapterParameters
import soph_config
from loguru import logger

#RANK = int(os.environ.get("OMPI_COMM_WORLD_RANK", "0"))
#WORLD_SIZE = int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1"))
RANK = int(os.environ.get("LOCAL_RANK", "0"))
WORLD_SIZE = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))

log_file = f"{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}/run_local_{RANK}.log"
if os.path.exists(log_file):
    os.remove(log_file)
logger.add(log_file, level=soph_config.SLOG_LEVEL)

DECODE_TOKEN_LEN = soph_config.DECODE_TOKEN_LEN
MAX_IMG_LEN = int(os.environ.get("MAX_IMG_LEN", "3000"))

question_list = ['What is this a picture of?\n\n', 'Tell a story based on the image.']
def qwen_question():
    return "What is this a picture of?\n\n"
def llava_question():
    return "What is shown in this image?"
def qwen_prompt_header():
    return ""
def llava_prompt_header():
    return "A chat between a curious human and an artificial intelligence assistant. \
                The assistant gives helpful, detailed, and polite answers to the human's questions. USER: ![]("
def qwen_prompt_tail():
    return ""
def llava_prompt_tail():
    return "ASSISTANT:"

def get_model_type(path):
    lpath = path.lower()
    if 'qwen' in lpath:
        return 'qwen'
    elif 'llava' in lpath:
        return 'llava'
    else:
        raise NotImplementedError(f"Model type not found.")

def get_prompt_header(model_type):
    if model_type == 'llava':
        return llava_prompt_header()
    elif model_type == 'qwen':
        return qwen_prompt_header()
    else:
        return ""
    
def get_prompt_tail(model_type):
    if model_type == 'llava':
        return llava_prompt_tail()
    elif model_type == 'qwen':
        return qwen_prompt_tail()
    else:
        return ""

def get_standard_question(model_type):
    if model_type == 'llava':
        return llava_question()
    elif model_type == 'qwen':
        return qwen_question()
    else:
        return "What is shown in this image?"

def get_pic(img_pth):
    with open(img_pth, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read())
    file_extension = img_pth.lower().split('.')[-1]
    img_type = {
        'jpg': 'image/jpeg',
        'jpeg': 'image/jpeg',
        'png': 'image/png',
    }
    mimetype = img_type.get(file_extension)
    if mimetype is None:
        raise ValueError(f"Unsupported image format: {img_pth}")
    return f"data:{mimetype};base64,{encoded_string.decode('utf-8')}"

def default_llava_model(path):
    dtype = "float16"
    if 'qwen' in path.lower():
        dtype = "bfloat16"
    
    ### TODO: Fix qwen2.5-vl bf16
    if 'qwen2.5-vl' in path.lower():
        dtype = "float16"

    model = get_model(
        model_id=path,
        lora_adapter_ids=[],
        revision=None,
        sharded=False,
        quantize=None,
        speculate=None,
        dtype=dtype,
        kv_cache_dtype=None,
        trust_remote_code=False,
        max_input_tokens=MAX_IMG_LEN,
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

def defatult_multi_batch_pb(num_request, img_pth, question, prompt_header, prompt_tail):
    if not os.path.exists(img_pth):
        import requests as rq
        os.makedirs(os.path.dirname(img_pth), exist_ok=True)
        response = rq.get("https://raw.githubusercontent.com/huggingface/text-generation-inference/main/integration-tests/images/chicken_on_money.png")
        if response.status_code == 200:
            with open(img_pth, 'wb') as f:
                f.write(response.content)
            logger.info(f"Input image does not exist, automatically downloading test image and saved to {img_pth}")
    image_instance = generate_pb2.Image()
    image_instance.data = open(img_pth, "rb").read()
    image_instance.mimetype = "image/png"

    img_chunk      = generate_pb2.InputChunk(image= image_instance)
    txt_head_chunk = generate_pb2.InputChunk(text = prompt_header)
    txt_tail_chunk = generate_pb2.InputChunk(text = question + prompt_tail)
    #Note: for VLM unit test, adjust the chunk list contents to fit the format requirements of different VLMs
    #input_chunks=generate_pb2.Input(chunks=[txt_head_chunk, img_chunk, txt_tail_chunk])
    # r_tmp =  ')' if not prompt_header else ''
    # input_str = f"{prompt_header}{get_pic(img_pth)}{r_tmp}{question}{prompt_tail}"

    #prepare request to generate a batch
    requests = []
    for i in range(num_request):
        requests.append(
            generate_pb2.Request(
                id=i,
                # inputs=input_str,
                input_chunks=generate_pb2.Input(
                    chunks=[txt_head_chunk, img_chunk, txt_tail_chunk]
                ),
                prefill_logprobs=False,
                truncate=MAX_IMG_LEN,
                parameters=default_pb_parameters(),
                stopping_parameters=default_pb_stop_parameters(DECODE_TOKEN_LEN),
            )
        )
    batch_pb = generate_pb2.Batch(id=1, requests=requests, size=num_request)
    return batch_pb


def test_whole_vlm(model_path, img_pth, question, batches):
    model_type = get_model_type(model_path)

    model = default_llava_model(model_path)
    prompt_header = get_prompt_header(model_type)
    prompt_tail = get_prompt_tail(model_type)
    if not question:
        question = get_standard_question(model_type)
    num_blocks = max(1024, (math.ceil((MAX_IMG_LEN + DECODE_TOKEN_LEN + len(prompt_header) + len(question) + len(prompt_tail)) / BLOCK_SIZE) * batches))
    logger.info(f"***num_blocks assigned for KV cache: {num_blocks}")
    enable_profile = soph_config.ENABLE_PROFILE
    book_keeping = soph_config.PROFILE_BOOK_KEEPING
    profile_starting_token = soph_config.PROFILE_STARTING_TOKEN
    max_record_num = int(1e6)

    for iter in range(2):
        if iter > 0:
            time.sleep(2)
            logger.info('Sleep for 2')
            torch_tpu.tpu.synchronize()
            torch_tpu.tpu.optimer_utils.OpTimer_reset()
            if enable_profile and i >= profile_starting_token:
               torch.ops.my_ops.enable_profile(max_record_num, True)
        cache_manager = model.init_kv_cache(
            num_blocks,
            model.num_layers,
            model.num_kv_heads,
            model.head_size,
            model.dtype,
            model.device,
        )
        batch_pb = defatult_multi_batch_pb(batches, img_pth, question, prompt_header, prompt_tail)
        next_batch = VlmCausalLMBatch.from_pb_processor(
            batch_pb, model.tokenizer, model.processor, model.model.config, model.dtype, model.device
        )
        generated_text = {}
        time_list = []
        for i in range(DECODE_TOKEN_LEN):
            os.environ['TOKEN_IDX'] = str(i)
            generate_start = time.time_ns()
            generations, next_batch, (forward_ns, decode_ns) = model.generate_token(
                next_batch
            )
            generate_end = time.time_ns()
            time_list.append(generate_end - generate_start)
            for generation in generations:
                if i == 0:
                    generated_text[generation.request_id] = generation.tokens.texts[0]
                else:
                    generated_text[generation.request_id] += generation.tokens.texts[0]
            logger.info(f"Token {i} {[g.tokens.texts[0] for g in generations]}")
            if next_batch is None:
                break

        if enable_profile and iter > 0:
            torch_tpu.tpu.optimer_utils.OpTimer_dump()
            torch.ops.my_ops.disable_profile()

        for key in generated_text.keys():
            logger.info(f"rank: {RANK}, Batch {key}: {generated_text[key]}")
        logger.warning(f'FTL: {time_list[0] / 1000**2:.1f}ms, TPS: {batches / np.mean(time_list[1:]) * 1000**3 if len(time_list)>2 else -1:.1f}')
        logger.warning(f'TTFT: {time_list[0] /1000**3:.3f}s, TPOT: {np.mean(time_list[1:]) /1000**3:.3f}s, Throughput: {batches / np.mean(time_list[1:]) *1000**3 if len(time_list)>2 else -1:.1f}, TPS: {1/ np.mean(time_list[1:]) *1000**3 if len(time_list)>2 else -1:.1f}')
        
        del cache_manager
        logger.info(f"-----------------------------")


def main_test():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-id', type=str, default='/data/llava-v1.6-vicuna-7b', help='Model path')
    parser.add_argument('--image', type=str, default='/data/images/chicken_on_money.png', help='Path to input image. (Supported image formats: png, jpg/jpeg)')
    parser.add_argument('--text', type=str, default="", help='Prompt text for the image')
    parser.add_argument('--batch', '-b', type=int, default=1, help='Number of batches to generate')
    args = parser.parse_args()
    test_whole_vlm(model_path=args.model_id, img_pth=args.image, question=args.text, batches=args.batch)

if __name__ == "__main__":
    main_test()
#test llava TP1:python test_whole_vlm.py --batch=1
#test llava TP2:CHIP_MAP=0,1 torchrun --nproc_per_node 2 --nnodes 1 test_whole_vlm.py  --batch=2
#test qwen2.5-vl TP1: python test_whole_vlm.py --model-id /data/Qwen2.5-VL-7B-Instruct
