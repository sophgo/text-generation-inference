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

os.environ['TPU_ALLOCATOR_FREE_DELAY_IN_MS'] = '200000'
logger.info(f"TPU_ALLOCATOR_FREE_DELAY_IN_MS: {os.environ.get('TPU_ALLOCATOR_FREE_DELAY_IN_MS')}")
#RANK = int(os.environ.get("OMPI_COMM_WORLD_RANK", "0"))
#WORLD_SIZE = int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1"))
RANK = int(os.environ.get("LOCAL_RANK", "0"))
WORLD_SIZE = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))

log_file = f"{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}/run_local_{RANK}.log"
if os.path.exists(log_file):
    os.remove(log_file)
logger.add(log_file, level=soph_config.SLOG_LEVEL)

MAX_IMG_LEN = 3000  # max token num of image part
#prompt_header = "User:![]("
#The following prompt_header may will optimize inference result.
prompt_header = "A chat between a curious human and an artificial intelligence assistant. \
                The assistant gives helpful, detailed, and polite answers to the human's questions. USER: ![]("
question_list = ['What is shown in this image?', 'Tell a story based on the image.']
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

def default_llava_model(model_pth):
    model_id = model_pth
    model = get_model(
        model_id=model_id,
        lora_adapter_ids=[],
        revision=None,
        sharded=False,
        quantize=None,
        speculate=None,
        dtype="float16",
        kv_cache_dtype=None,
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

def defatult_multi_batch_pb(num_request, max_new_tokens, img_pth, question):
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
    image_instance.mimetype = "image/jpeg"

    img_chunk = generate_pb2.InputChunk(image=image_instance)
    txt_head_chunk = generate_pb2.InputChunk(text = prompt_header)
    txt_tail_chunk = generate_pb2.InputChunk(text = question + "ASSISTANT:")
    #Note: for VLM unit test, adjust the chunk list contents to fit the format requirements of different VLMs
    #input_chunks=generate_pb2.Input(chunks=[txt_head_chunk, img_chunk, txt_tail_chunk])
    input_str = f"{prompt_header}{get_pic(img_pth)}){question}ASSISTANT:"

    #prepare request to generate a batch
    requests = []
    for i in range(num_request):
        requests.append(
            generate_pb2.Request(
                id=i,
                inputs=input_str,
                input_chunks=generate_pb2.Input(
                    chunks=[txt_head_chunk, img_chunk, txt_tail_chunk]
                ),
                prefill_logprobs=False,
                truncate=MAX_IMG_LEN+max_new_tokens+len(prompt_header)+len(question),
                parameters=default_pb_parameters(),
                stopping_parameters=default_pb_stop_parameters(max_new_tokens),
            )
        )
    batch_pb = generate_pb2.Batch(id=1, requests=requests, size=num_request)
    return batch_pb


def test_whole_model(model_pth, img_pth, question, max_new_tokens, batches):
    model = default_llava_model(model_pth)
    num_blocks = max(1024, (math.ceil((MAX_IMG_LEN + max_new_tokens + len(prompt_header) + len(question)) / BLOCK_SIZE) * batches))
    logger.info(f"***num_blocks assigned for KV cache: {num_blocks}")
    enable_profile = soph_config.ENABLE_PROFILE
    book_keeping = soph_config.PROFILE_BOOK_KEEPING
    # decode_only = soph_config.PROFILE_DECODE_ONLY
    max_record_num = int(1e6)

    for iter in range(2):
        if iter > 0:
            time.sleep(2)
            torch_tpu.tpu.optimer_utils.OpTimer_reset()
            #if not decode_only and enable_profile:
            #    torch.ops.my_ops.enable_profile(max_record_num, True)
        cache_manager = model.init_kv_cache(
            num_blocks,
            model.num_layers,
            model.num_kv_heads,
            model.head_size,
            model.dtype,
            model.device,
        )
        batch_pb = defatult_multi_batch_pb(batches, max_new_tokens, img_pth, question)
        next_batch = VlmCausalLMBatch.from_pb_processor(
            batch_pb, model.tokenizer, model.processor, model.model.config, model.dtype, model.device
        )
        generated_text = {}
        time_list = []
        for i in range(max_new_tokens):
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
            if iter > 0:
                torch_tpu.tpu.optimer_utils.OpTimer_dump()
                #torch.ops.my_ops.disable_profile()
        for key in generated_text.keys():
            logger.info(f"rank: {RANK}, Batch {key}: {generated_text[key]}")
        logger.warning(f'FTL: {time_list[0] / 1000**2:.1f}ms, TPS: {batches / np.mean(time_list[1:]) * 1000**3:.1f}')
        del cache_manager
        logger.info(f"-----------------------------")


def main_test():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='/data/llava-v1.6-vicuna-7b/', help='Path to model weights')
    parser.add_argument('--image', type=str, default='/data/images/chicken_on_money.png', help='Path to input image. (Supported image formats: png, jpg/jpeg)')
    parser.add_argument('--text', type=str, default=question_list[0], help='Prompt text for the image')
    parser.add_argument('--max_new_tokens', type=int, default=20, help='Max number of tokens to generate')
    parser.add_argument('--batch', type=int, default=1, help='Number of batches to generate')
    args = parser.parse_args()
    test_whole_model(model_pth=args.model, img_pth=args.image, question=args.text,  max_new_tokens=args.max_new_tokens, batches=args.batch)

if __name__ == "__main__":
    main_test()
#test llava TP1:python test_whole_llava.py --batch=1
#test llava TP2:CHIP_MAP=0,1 torchrun --nproc_per_node 2 --nnodes 1 test_whole_llava.py  --batch=2