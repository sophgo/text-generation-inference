import os
import argparse
import numpy as np

RANK = int(os.environ.get("LOCAL_RANK", "0"))
WORLD_SIZE = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))

import sys, time
from loguru import logger

parser = argparse.ArgumentParser()
parser.add_argument(
    "--model",
    type=str,
    required=True,
    choices=["llama2-70b", "llama2-7b", "llama3-70b", "llama3.1-8b", "llama3.1-70b",
             "qwen2-72b", "qwen2.5-32b", "qwen2.5-14b", "qwen2-7b",  "qwen2-57b-a14b", "qwen3-32b", "qwen3-4b",  "qwen3-30b-a3b", "qwen3-235b-a22b", "qwq",
             "deepseek_v2", "deepseek_v3", "deepseek_r1"],
    help="Model name to test (e.g., llama2-70b, llama2-7b, llama3-70b, llama3.1-8b, qwen2-72b, qwen2.5-32b, qwen2.5-14b, qwen2-7b, qwen2-57b-a14b, qwen3-32b, qwen3-30b-a3b, qwen3-235b-a22b, deepseek_v2, deepseek_v3, deepseek_r1, qwq",
)
parser.add_argument(
    "--quantize",
    type=str,
    default=None,
    choices=["gptq", "awq"],
    help="Quantization method (e.g., gptq, awq)",
)
parser.add_argument("--batch", type=int, default=1, help="Batch size for testing")
parser.add_argument("--path", type=str, default="/data", help="Path to model dir")
parser.add_argument("--mode", type=str, default="chat", choices=["chat", "generation"], help="Run with chat mode or generation mode")
args = parser.parse_args()

fmt = (
    "<green>[Rank "+str(RANK)+"] {time:HH:mm:ss.SSS}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> "
    "- <level>{message}</level>"
)
config = {
    "handlers": [
        {"sink": sys.stderr, "format": fmt},
    ],
}
logger.configure(**config)

import torch
import torch_tpu
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed
import logging
import math
# import sccl
from text_generation_server.pb import generate_pb2
from text_generation_server.models.flash_causal_lm import FlashCausalLMBatch
from text_generation_server.models import Model, get_model
from text_generation_server.utils.adapter import AdapterParameters
from text_generation_server.models.globals import (
    set_adapter_to_index,
    BLOCK_SIZE
)

import soph_config

log_file = f"{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}/run_local_{RANK}.log"
if os.path.exists(log_file):
    os.remove(log_file)
logger.add(log_file, level=soph_config.SLOG_LEVEL)

DECODE_TOKEN_LEN = soph_config.DECODE_TOKEN_LEN
CONTEXT_LEN = soph_config.CONTEXT_LEN


def default_llama_model(model, quantize, path):
    model_configs = {
        "llama2-70b": {
            "gptq": {"model_id": "Llama-2-70B-Chat-GPTQ", "dtype": "float16"},
            "default": {"model_id": "Llama-2-70b-chat-hf", "dtype": "float16"}
        },
        "llama2-7b": {
            "gptq": {"model_id": "Llama-2-7b-Chat-GPTQ", "dtype": "float16"},
            "default": {"model_id": "llama-2-7b-chat-hf", "dtype": "float16"},
        },
        "llama3-70b": {
            "gptq": {"model_id": "Meta-Llama-3-70B-Instruct-GPTQ-Int4", "dtype": "float16"},
            "default": {"model_id": "Llama-3-70B-Instruct", "dtype": "float16"}
        },
        "llama3.1-8b": {
            "gptq": {"model_id": "Meta-Llama-3.1-8B-Instruct-GPTQ-Int4", "dtype": "float16"},
            "default": {"model_id": "Meta-Llama-3.1-8B-Instruct", "dtype": "float16"}},
        "qwen2-72b": {
            "gptq": {"model_id": "Qwen2-72B-Instruct-GPTQ-Int4", "dtype": "float16"},
            "default": {"model_id": "Qwen2-72B-Instruct", "dtype": "bfloat16"}
        },
        "qwq": {
            "awq": {"model_id": "QwQ-32B-AWQ","dtype": "float16"},
            "default": {"model_id": "QwQ-32B", "dtype": "bfloat16"}
        },
        "qwen2-7b": {
            "gptq": {"model_id": "Qwen2-7B-Instruct-GPTQ-Int4", "dtype": "float16"},
            "default": {"model_id": "Qwen2-7B", "dtype": "bfloat16"}
        },
        "qwen2.5-14b": {
            "gptq": {"model_id": "Qwen2.5-14B-Instruct-GPTQ-Int4", "dtype": "float16"},
            "default": {"model_id": "Qwen2.5-14B-Instruct", "dtype": "bfloat16"}
        },
        "qwen2-57b-a14b": {
            "gptq": {"model_id": "Qwen2-57B-A14B-Instruct-GPTQ-Int4","dtype": "float16"},
            "default": {"model_id": "Qwen2-57B-A14B-Instruct", "dtype": "bfloat16"}
        },
        "qwen3-32b": {
            "gptq": {"model_id": "Qwen3-32B-GPTQ-Int4","dtype": "bfloat16"},
            "default": {"model_id": "Qwen3-32B", "dtype": "bfloat16"}
        },
        "qwen3-30b-a3b": {
            "gptq": {"model_id": "Qwen3-30B-A3B-GPTQ-Int4","dtype": "float16"},
            "default": {"model_id": "Qwen3-30B-A3B", "dtype": "bfloat16"}
        },
        "qwen3-235b-a22b": {
            "gptq": {"model_id": "Qwen3-235B-A22B-GPTQ-Int4","dtype": "float16"},
            "default": {"model_id": "Qwen3-235B-A22B", "dtype": "bfloat16"}
        },
        "deepseek_v2": {
            "gptq": {"model_id": "DeepSeek-V2-Lite-chat", "dtype": "bfloat16"},
            "default": {"model_id": "DeepSeek-V2-Lite-Chat", "dtype": "bfloat16"},
        },
        "deepseek_v3": {
            "gptq": {"model_id": "DeepSeek-V3", "dtype": "bfloat16"},
            "default": {"model_id": "DeepSeek-V3", "dtype": "bfloat16"},
        },
        "deepseek_r1": {
            "default": {"model_id": "DeepSeek-R1", "dtype": "bfloat16"},
        },
        "qwen2.5-32b": {
            "gptq": {"model_id": "Qwen2.5-32B-Instruct-GPTQ-Int4","dtype": "float16"},
            "default": {"model_id": "Qwen2.5-32B-Instruct", "dtype": "bfloat16"}
        },
        "qwen3-4b": {
            "gptq": {"model_id": "Qwen3-4B-GPTQ-Int4","dtype": "float16"},
            "default": {"model_id": "Qwen3-4B", "dtype": "bfloat16"}
        },
        "llama3.1-70b": {
            "gptq": {"model_id": "Llama-3.1-70B-Instruct-GPTQ-Int4", "dtype": "float16"},
            "default": {"model_id": "Llama-3.1-70B-Instruct", "dtype": "float16"}
        },
    }
    model_info = model_configs.get(model, {}).get(quantize, model_configs.get(model, {}).get("default"))

    if model_info is None:
        raise ValueError(f"Unsupported model or quantization: {model}, {quantize}")

    model_id = os.path.join(path, model_info["model_id"])
    dtype = model_info["dtype"]

    model = get_model(
        model_id=model_id,
        lora_adapter_ids=[],
        revision=None,
        sharded=False,
        quantize=None,
        speculate=None,
        dtype=dtype,
        kv_cache_dtype=None,
        trust_remote_code=False,
        max_input_tokens=512,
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


def default_pb_stop_parameters(max_new_tokens=100):
    return generate_pb2.StoppingCriteriaParameters(
        stop_sequences=[], max_new_tokens=max_new_tokens
    )

def qwen_chat_wrapper(question):
    return f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"

def llama_chat_wrapper(question):
    return f"<s>[INST] <<SYS>>\nYou are a helpful assistant.\n<</SYS>>\n\n{question}[/INST]"

def deepseek_chat_wrapper(question):
    res = f"<｜begin▁of▁sentence｜><｜User｜>{question}<｜Assistant｜>"
    return res

# group model by model structure
llama_models = ["llama2-7b", "llama3-70b", "llama3.1-8b", "llama3.1-70b"]
qwen_models = ["qwen2.5-32b", "qwen2.5-14b", "qwen2-7b", "qwen2-72b", "qwen2-57b-a14b", "qwen3-32b", "qwen3-4b", "qwen3-30b-a3b", "qwen3-235b-a22b", "qwq"]
deepseek_models = ["deepseek_v2", "deepseek_v3", "deepseek_r1"]
# decide the chat wrapper by model type
CHAT_WRAPPER = {model: llama_chat_wrapper for model in llama_models}
CHAT_WRAPPER.update({model: qwen_chat_wrapper for model in qwen_models})
CHAT_WRAPPER.update({model: deepseek_chat_wrapper for model in deepseek_models})

llama_wrapper_token = 27
qwen_wrapper_token = 19
deepseek_wrapper_token = 3
CHAT_WRAPPER_TOKEN_NUM = {model: llama_wrapper_token for model in llama_models}
CHAT_WRAPPER_TOKEN_NUM.update({model: qwen_wrapper_token for model in qwen_models})
CHAT_WRAPPER_TOKEN_NUM.update({model: deepseek_wrapper_token for model in deepseek_models})


def defatult_multi_batch_pb(num_request, mode="chat"):
    if os.path.exists('questions.txt'):
        with open('questions.txt', 'r', encoding='utf-8') as f:
            questions = [line.strip() for line in f.readlines() if line.strip() and not line.startswith('#')]
        if len(questions) < num_request:
            logging.error(f'Size mismatch: The number of questions is {len(questions)}, which is smaller than {num_request}.')
        question_length = [int(line.strip()) for line in open("questions_length.txt")]
    else:
        questions = [
            "What is Deep Learning?",
            # "What is TPU?",
            # "Consider a scenario where an autonomous vehicle must make an ethical decision between two unavoidable outcomes: saving the passengers inside the vehicle or protecting pedestrians. Discuss how a large language model (LLM) could be integrated into the vehicle's decision-making system to assist with ethical considerations. What are the potential benefits and limitations of relying on an LLM for such critical decisions?",
        ] * num_request
        question_length = [5] * num_request

    if mode == "chat":
        questions = [CHAT_WRAPPER[args.model](question + ". " * max(0, CONTEXT_LEN - qlen - CHAT_WRAPPER_TOKEN_NUM[args.model])) for qlen, question in zip(question_length, questions)]
    elif mode == "generation":
        questions = [". " * max(0, CONTEXT_LEN - 5) + question for question in questions]
    PRINT_LEN = 1024
    if CONTEXT_LEN > PRINT_LEN:
        questions_p = [question[:PRINT_LEN] + " ..." for question in questions]
        logger.info(f"Questions: {questions_p}")
    else:
        logger.info(f"Questions: {questions}")

    requests = []
    for i in range(num_request):
        requests.append(
            generate_pb2.Request(
                id=i,
                inputs=questions[i],
                input_chunks=generate_pb2.Input(
                    chunks=[generate_pb2.InputChunk(text=questions[i])]
                ),
                prefill_logprobs=False,
                truncate=CONTEXT_LEN + 50,
                parameters=default_pb_parameters(),
                stopping_parameters=default_pb_stop_parameters(DECODE_TOKEN_LEN),
            )
        )
    batch_pb = generate_pb2.Batch(id=1, requests=requests, size=num_request)
    return batch_pb


def test_whole_model(batches=1, model_id="llama", model_path='/data', quantize=None, mode="chat"):
    logger.info(f"Model id: {model_id}, Quantize: {quantize}, Batch: {batches}")
    chat_token_num = CHAT_WRAPPER_TOKEN_NUM[model_id] if (mode == "chat") else 0
    os.environ['chat_token_num'] = str(chat_token_num)
    model = default_llama_model(model_id, quantize, model_path)
    num_blocks = max(1024,(math.ceil((CONTEXT_LEN + DECODE_TOKEN_LEN + chat_token_num) / BLOCK_SIZE) * batches))
    enable_profile = soph_config.ENABLE_PROFILE
    book_keeping = soph_config.PROFILE_BOOK_KEEPING
    profile_starting_token = soph_config.PROFILE_STARTING_TOKEN
    max_record_num = int(1e6)

    prof = None

    for it in range(2):
        if it > 0:
            logger.info('Sleep for 2')
            time.sleep(2)
        # logger.info(f"---------Iteration: {it}; TP2, CONTEXT_LEN={CONTEXT_LEN_list[it]}; DECODE_TOKEN_LEN={DECODE_TOKEN_LEN_list[it]}; Batch = {BATCH_list[it]}; {model_id}--------")
        cache_manager = model.init_kv_cache(
            num_blocks,
            model.num_layers,
            model.num_kv_heads,
            model.head_size,
            model.dtype,
            model.device,
        )
        batch_pb = defatult_multi_batch_pb(batches, mode)
        next_batch = FlashCausalLMBatch.from_pb(
            batch_pb, model.tokenizer, model.dtype, model.device
        )

        generated_text = {}
        time_list = []
        for i in range(soph_config.DECODE_TOKEN_LEN):
            if it > 0 and enable_profile and i >= profile_starting_token:
                torch.ops.my_ops.enable_profile(max_record_num, book_keeping)

            if prof is None and RANK == 0 and soph_config.ENABLE_TORCH_PROFILE and it > 0 and i >= profile_starting_token:
                from torch.profiler import profile, ProfilerActivity
                activities = [ProfilerActivity.CPU]
                prof = profile(activities=activities)
                prof.start()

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

        if enable_profile and it > 0:
            #torch_tpu.tpu.optimer_utils.OpTimer_dump()
            torch.ops.my_ops.disable_profile()

        if prof is not None:
            prof.stop()
            prof.export_chrome_trace("profile.trace.json")

        for key in generated_text.keys():
            logger.info(f"rank: {RANK}, Batch {key}: {generated_text[key]}")
        logger.warning(f'FTL: {time_list[0] / 1000**2:.1f}ms, TPS: {batches / np.mean(time_list[1:]) * 1000**3:.1f}')
        logger.warning(f'TTFT: {time_list[0] /1000**3:.3f}s, TPOT: {np.mean(time_list[1:]) /1000**3:.3f}s, Throughput: {batches / np.mean(time_list[1:]) *1000**3:.1f}, TPS: {1/ np.mean(time_list[1:]) *1000**3:.1f}')


        del cache_manager
        logger.info(f"-----------------------------")


if __name__ == "__main__":
    test_whole_model(
        batches=args.batch,
        model_id=args.model,
        quantize=args.quantize,
        model_path=args.path,
        mode=args.mode)

# DECODE_TOKEN_LEN=64 torchrun --nproc_per_node 2 --nnodes 1 server/tests/soph_test/test_whole_parallel.py
# torchrun --nproc_per_node 2 --nnodes 1 test_whole_parallel.py --model deepseek_v3
