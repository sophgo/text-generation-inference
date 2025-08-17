import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed
from PIL import Image
import base64
import os, time
import numpy as np
import math
# import sccl
import sys
import argparse
from transformers.configuration_utils import PretrainedConfig
from text_generation_server.models import ModelType
from text_generation_server.pb import generate_pb2
from text_generation_server.models.flash_causal_lm import FlashCausalLMBatch
from text_generation_server.models import Model, get_model
from text_generation_server.utils.adapter import AdapterParameters
from text_generation_server.models.globals import set_adapter_to_index, BLOCK_SIZE
import soph_config
from loguru import logger
from datetime import datetime
from torch_tpu.utils.collect_env import get_pretty_env_info, pretty_version_info, collect_cpu_performance
from torch_tpu.tpu.versions import versions
import traceback

RANK = int(os.environ.get("LOCAL_RANK", "0"))
WORLD_SIZE = int(os.getenv('WORLD_SIZE', '1'))
MAX_IMG_TOKEN = soph_config.MAX_IMG_TOKEN
ENABLE_PROFILE = soph_config.ENABLE_PROFILE
BOOK_KEEPING = soph_config.PROFILE_BOOK_KEEPING

log_file = f"{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}/run_local_{RANK}.log"
if os.path.exists(log_file):
    os.remove(log_file)
logger.add(log_file, level=soph_config.SLOG_LEVEL)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-id",
        type=str,
        required=True,
        help="The path of the model to load.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default=None,
        choices=["float16", "bfloat16"],
        help="The dtype to be forced upon the model.",
    )
    parser.add_argument("--batch", type=int, default=1, help="Batch size for testing")
    parser.add_argument(
        "--input-length",
        type=int,
        default=4096,
        help="If specified, input tokens will be padded to this length",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="Maximum number of tokens to generate",
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices=["chat", "generate"],
        default="chat",
        help="Inference mode, chat or generate, defaults to chat.",
    )

    parser.add_argument(
        "--save-results",
        action='store_true',
        help="save performance results in csv file."
    )

    parser.add_argument(
        "--quality-check",
        action='store_true',
        help="Quality check of Generated text. API_KEY is required for this mode.",
    )

    parser.add_argument(
        "--save-json",
        type=str,
        help="Save outputs to specified file in json format.",
    )

    args = parser.parse_args()

    if args.mode == "chat" and "--input-length" in sys.argv:
        logger.warning("input tokens will only be truncated but not be padded to input-length when --mode is chat.")
    if args.quality_check and not os.getenv('API_KEY'):
        parser.error("API_KEY must be provide for --quality-check.")

    return args


def apply_chat_template(question):
    messages = [
        {"role": "system", "content": "You are a helpful assistant.",},
        {"role": "user", "content": f"{question}"},
    ]
    return messages


def setup_model(model_id, dtype, max_input_length):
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
        max_input_tokens=max(max_input_length, 128),
    )
    set_adapter_to_index({})
    return model

def init_kvcache(model, num_blocks):
    cache_manager = model.init_kv_cache(
        num_blocks,
        model.num_layers,
        model.num_kv_heads,
        model.head_size,
        model.dtype,
        model.device,
    )
    return cache_manager


def gen_test_batch(
    model, batch_size, input_length, max_new_tokens, chat_mode: bool = False
):
    def gen_batch_pb(batch_size):
        test_text = gen_test_case(batch_size, input_length, chat_mode)
        if chat_mode:
            test_text = [model.tokenizer.apply_chat_template(apply_chat_template(text), tokenize=False) for text in test_text]
        return generate_pb2.Batch(
            id=1,
            requests=[
                generate_pb2.Request(
                    id=i,
                    inputs=test_text[i],
                    input_chunks=generate_pb2.Input(
                        chunks=[generate_pb2.InputChunk(text=test_text[i])],
                    ),
                    prefill_logprobs=False,
                    truncate=input_length,
                    parameters=generate_pb2.NextTokenChooserParameters(
                        temperature=1.0,
                        repetition_penalty=1.0,
                        top_k=0,
                        top_p=1.0,
                        typical_p=1.0,
                        do_sample=False,
                    ),
                    stopping_parameters=generate_pb2.StoppingCriteriaParameters(
                        stop_sequences=[], max_new_tokens=max_new_tokens
                    ),
                )
                for i in range(batch_size)
            ],
            size=batch_size,
        )

    def gen_test_case(batch_size, input_length, chat: False):
        questions = []
        if chat:
            if os.path.exists('questions.txt'):
                with open('questions.txt', 'r', encoding='utf-8') as f:
                    questions = [line.strip() for line in f.readlines() if line.strip() and not line.startswith('#')]
                if len(questions) < batch_size:
                    logger.error(f'Size mismatch: The number of questions is {len(questions)}, which is smaller than {batch_size}.')
            else:
                questions = [
                    "What is Deep Learning?",
                ] * batch_size
        else:
            prompt_pth = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset', "wikipedia/llm_survey.txt")
            with open(prompt_pth, 'r', encoding='utf-8') as f:
                questions = [f.read()] * batch_size

        return questions

    model.tokenizer.truncation_side = "left" if chat_mode else "right"
    batch_pb = gen_batch_pb(batch_size)
    return FlashCausalLMBatch.from_pb(
        batch_pb, model.tokenizer, model.dtype, model.device
    )

def gen_vlm_test_batch(
    model, batch_size, input_length, max_new_tokens, chat_mode
):
    def prepare_image(img_pth):
        if not os.path.exists(img_pth):
            try:
                import requests as rq
                os.makedirs(os.path.dirname(img_pth), exist_ok=True)
                response = rq.get("https://raw.githubusercontent.com/huggingface/text-generation-inference/main/integration-tests/images/chicken_on_money.png")
                response.raise_for_status()
                with open(img_pth, 'wb') as f:
                    f.write(response.content)
                logger.info(f"Input image does not exist, automatically downloading test image and saved to {img_pth}")
            except Exception as e:
                logger.error(f"Failed to download image: {e}")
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

    def gen_batch_pb(batch_size):
        image_instance = generate_pb2.Image()
        image_instance.data = open(img_pth, "rb").read()
        image_instance.mimetype = "image/jpeg"
        img_chunk = generate_pb2.InputChunk(image=image_instance)
        question = "What is shown in this image?"
        prompt_header = "A chat between a curious human and an artificial intelligence assistant. \
                        The assistant gives helpful, detailed, and polite answers to the human's questions. USER: ![]("
        txt_head_chunk = generate_pb2.InputChunk(text = prompt_header)
        txt_tail_chunk = generate_pb2.InputChunk(text = question + "ASSISTANT:")
        input_str = f"{prompt_header}{get_pic(img_pth)}){question}ASSISTANT:"
        return generate_pb2.Batch(
            id=1,
            requests=[
                generate_pb2.Request(
                    id=i,
                    inputs=input_str,
                    input_chunks=generate_pb2.Input(
                        chunks=[txt_head_chunk, img_chunk, txt_tail_chunk]
                    ),
                    prefill_logprobs=False,
                    truncate=65536, #set to 65536 to avoid truncation
                    parameters=generate_pb2.NextTokenChooserParameters(
                        temperature=1.0,
                        repetition_penalty=1.0,
                        top_k=0,
                        top_p=1.0,
                        typical_p=1.0,
                        do_sample=False,
                    ),
                    stopping_parameters=generate_pb2.StoppingCriteriaParameters(
                        stop_sequences=[], max_new_tokens=max_new_tokens
                    ),
                )
                for i in range(batch_size)
            ],
            size=batch_size,
        )

    img_pth = "dataset/images/chicken_on_money.png"
    prepare_image(img_pth)
    batch_pb = gen_batch_pb(batch_size)
    from text_generation_server.models.vlm_causal_lm import VlmCausalLMBatch
    return VlmCausalLMBatch.from_pb_processor(
        batch_pb, model.tokenizer, model.processor, model.model.config, model.dtype, model.device
    )

def init_cache_and_batch(model, model_type, batch, input_length, max_new_tokens, chat_mode):
    if model_type in ["llava_next", "qwen2_vl", "qwen2_5_vl"]:
        num_blocks = math.ceil(math.ceil((input_length + max_new_tokens + MAX_IMG_TOKEN) / BLOCK_SIZE) * batch / 1024) * 1024
        cache_manager = init_kvcache(model, num_blocks)
        next_batch = gen_vlm_test_batch(
            model, batch, input_length, max_new_tokens, chat_mode
        )
    elif model_type in ["llama", "qwen2", "qwen2_moe", "qwen3", "qwen3_moe", "deepseek_v3"]:
        num_blocks = math.ceil(math.ceil((input_length + max_new_tokens) / BLOCK_SIZE) * batch / 1024) * 1024
        cache_manager = init_kvcache(model, num_blocks)
        next_batch = gen_test_batch(
            model, batch, input_length, max_new_tokens, chat_mode
        )
    else:
        logger.warning(f"model_type: {model_type} not in SOPHTPU supported models, constructing test batch for flash_causal_lm")
        num_blocks = math.ceil(math.ceil((input_length + max_new_tokens) / BLOCK_SIZE) * batch / 1024) * 1024
        cache_manager = init_kvcache(model, num_blocks)
        logger.info(f"model_type: {model_type} in soph_flash_causal_lm, constructing test batch for flash_causal_lm")
        next_batch = gen_test_batch(
            model, batch, input_length, max_new_tokens, chat_mode
        )
    return cache_manager, next_batch


def test_whole_model(
    model_id, dtype, batch, input_length, max_new_tokens, chat_mode:bool = False, quality_check:bool = False
):
    model = setup_model(
        model_id=model_id,
        dtype=dtype,
        max_input_length=input_length,
    )
    config_dict, _ = PretrainedConfig.get_config_dict(model_id)
    model_type = config_dict.get("model_type", None)

    profile_starting_token = soph_config.PROFILE_STARTING_TOKEN
    prof = None

    for repeat_i in range(2):
        logger.warning(f'================================ Run iter: {repeat_i + 1} ================================')
        cache_manager, next_batch = init_cache_and_batch(model, model_type, batch, input_length, max_new_tokens, chat_mode)
        input_text = {i: model.tokenizer.decode(tokens) for i, tokens in enumerate(next_batch.all_input_ids)}
        input_tokens_len = [len(b) for b in next_batch.all_input_ids]
        
        generated_text = {}
        time_list = []
        generated_ids = {}
        generated_tokens_len = [0 for _ in range(batch)]
        for i in range(max_new_tokens):
            if repeat_i > 0 and ENABLE_PROFILE and i >= profile_starting_token:
                torch.ops.my_ops.enable_profile(int(1e6), BOOK_KEEPING)

            if RANK == 0 and prof is None and soph_config.ENABLE_TORCH_PROFILE and repeat_i > 0 and i >= profile_starting_token:
                from torch.profiler import profile, ProfilerActivity
                activities = [ProfilerActivity.CPU]
                prof = profile(activities=activities)
                prof.start()

            os.environ["TOKEN_IDX"] = str(i)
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
                generated_ids.setdefault(generation.request_id, []).extend(generation.tokens.token_ids)
                generated_tokens_len[generation.request_id] += 1
            # logger.info(f"rank: {RANK}, Token {i} {[g.tokens.texts[0] for g in generations]}")
            logger.info(f"Token {i} {[g.tokens.texts[0] for g in generations]}")
            if not next_batch:
                break

        logger.info(f'Real input text: {input_text}')
        for key in generated_text.keys():
            logger.info(f"rank: {RANK}, Batch {key}: {generated_text[key]}")

    FTL_ms = time_list[0] / 1000**2
    TPS = batch / np.mean(time_list[1:]) * 1000**3

    logger.warning(
        f"rank: {RANK}, Real input length: {input_tokens_len}, real output length: {generated_tokens_len}"
    )
    logger.warning(
        f"rank: {RANK}, FTL: {FTL_ms:.1f}ms, TPS: {TPS:.1f}"
    )
    if repeat_i > 0 and ENABLE_PROFILE:
        torch.ops.my_ops.disable_profile()
    if prof is not None:
        prof.stop()
        prof.export_chrome_trace("profile.trace.json")

    del cache_manager
    logger.info(f"-----------------------------")

    quality_results = []
    if RANK == 0:
        print(f'========================== Test Summary ==========================')
        print(f'FTL: {FTL_ms:.1f} ms')
        print(f'TPS: {TPS:.1f}')
        if quality_check:
            from soph_utils import LLMQualityChecker
            quality_checker = LLMQualityChecker()
            print(f'------------ Quality Check -------------')
            for i, (prompt, generated) in enumerate(zip(input_text.values(), generated_text.values())):
                if prompt not in list(input_text.values())[:i] or 1:
                    res = quality_checker.check_quality(prompt=prompt, generated=generated)
                    quality_results.append(res)
                    print(f'### Quality Check for Batch {i}: \n{res}')
        print(f'==================================================================')

    return input_text, generated_text, input_tokens_len, generated_tokens_len, FTL_ms, TPS, quality_results, generated_ids


def collect_meta(args):
    """
    收集环境信息，包括CPU性能、TPU版本、torch版本和系统环境
    Collect environment information including CPU performance, TPU versions, torch version and system environment
    """
    from uuid import uuid4
    try:
        torch_version_info = pretty_version_info()
    except Exception as e:
        logger.error(f"Failed to collect torch version info: {e}")
        torch_version_info = traceback.format_exc()

    return {
        "uuid": str(uuid4()),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "cpu": collect_cpu_performance(),
        "tpu": versions(),
        "torch": torch_version_info,
        "sys_env": dict(os.environ),
        "tgi": {
            "exec_file": os.path.abspath(__file__),
        },
    }


if __name__ == "__main__":
    args = parse_args()
    meta = collect_meta(args)
    if args.save_json == 'auto':
        abs_dir = os.path.join('/record/tgi_results', datetime.now().strftime("%Y-%m-%d-%H-%M-%S"))
        os.makedirs(abs_dir, exist_ok=True)
        assert os.access(abs_dir, os.W_OK), f"Permission denied: {abs_dir}"

    logger.warning(f"ARGS: {args}")
    (
        input_text,
        generated_text,
        real_input_len,
        real_output_len,
        FTL_ms,
        TPS,
        quality_results,
        generated_ids,
    ) = test_whole_model(
        model_id=args.model_id,
        dtype=args.dtype,
        batch=args.batch,
        input_length=args.input_length,
        max_new_tokens=args.max_new_tokens,
        chat_mode=args.mode == "chat",
        quality_check=args.quality_check,
    )
    # 保存JSON结果 - Save JSON results
    if args.save_json:
        # 确保目录存在 - Ensure directory exists

        import json
        if args.save_json == 'auto':
            # 构建保存的数据结构 - Build data structure to save
            file_name = f"ret_{RANK}.json"
            abs_dir = os.path.join('/record/tgi_results', datetime.now().strftime("%Y-%m-%d-%H-%M-%S"))
            os.makedirs(abs_dir, exist_ok=True)
            json_data = {
                "schema_version": "v2",
                "benchmark": {
                    "model_id": args.model_id,
                    "dtype": args.dtype,
                    "batch_size": args.batch,
                    "input_length": args.input_length,
                    "max_new_tokens": args.max_new_tokens,
                    "mode": args.mode,
                    "world_size": WORLD_SIZE,
                },
                "meta": meta,
                "performance": {
                    "FTL_ms": FTL_ms,
                    "TPS": TPS,
                },
                "quality": quality_results,
                "data": {
                    "text_input": input_text,
                    "text_generated": generated_text,
                    "real_input_len": real_input_len,
                    "real_output_len": real_output_len,
                    "text_generated_ids": generated_ids,
                }
            }
        else:
            if args.save_json.endswith('.json'):
                file_name = args.save_json.replace(".json", f"_{RANK}.json")
            else:
                file_name = f"{args.save_json}_{RANK}.json"
            abs_dir = os.path.dirname(os.path.abspath(args.save_json))
            os.makedirs(abs_dir, exist_ok=True)

            json_data = {
                "FTL_ms": FTL_ms,
                "TPS": TPS,
                "text_input": input_text,
                "text_generated": generated_text,
                "real_input_len": real_input_len,
                "real_output_len": real_output_len,
                "text_generated_ids": generated_ids,
                "quality": quality_results,
                "meta": meta,
            }

        # 保存到文件，添加rank后缀 - Save to file with rank suffix
        output_file = os.path.join(abs_dir, file_name)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(
                json_data,
                f,
                ensure_ascii=False,
                indent=4,
            )
        logger.info(f"Results saved to {output_file}")
    if args.save_results and RANK == 0:
        import pandas as pd
        df = pd.DataFrame(
            [
                {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "model_id": args.model_id,
                    "dtype": args.dtype,
                    "batch_size": args.batch,
                    "input_length": args.input_length,
                    "max_new_tokens": args.max_new_tokens,
                    "mode": args.mode,
                    "text_input": input_text,
                    "text_generated": generated_text,
                    "real_input_len": real_input_len,
                    "real_output_len": real_output_len,
                    "TP": WORLD_SIZE,
                    "FTL_ms": FTL_ms,
                    "TPS": TPS,
                    "quality": quality_results,
                }
            ]
        )
        output_file = f"results_{soph_config.RANK}.csv"
        df.to_csv(
            output_file, mode="a", header=not os.path.exists(output_file), index=False
        )
        logger.info(f"Results saved to {output_file}")

# python test_model.py --model-id /data/llama-2-7b-chat-hf/ --max-new-tokens=20 --mode chat
# python test_model.py --model-id /data/llava-v1.6-vicuna-7b/ --max-new-tokens 20  --mode generate
# CHIP_MAP=0,1 torchrun --nproc_per_node 2 --nnodes 1 test_model.py --model-id /data/llava-v1.6-vicuna-7b/ --max-new-tokens 20 --mode generate

"""
帮助信息:
此脚本用于测试SOPH-TGI内LLM推理性能，可使用以下参数指定模型路径、数据类型、批大小、及推理模式。

参数说明:
--model-id: 必需参数，指定要加载的模型的路径。
--dtype: 可选参数，指定强制加载的模型的数据类型，可选值为 float16 和 bfloat16, 默认按模型本身配置数据类型加载。
--batch: 可选参数，默认构造单测批次为1。
--input-length: 可选参数，若指定，输入token将被填充为该长度。
--max-new-tokens: 可选参数，指定要生成的最大token数，默认值为 128。
--mode: 可选参数，指定运行模式，可选值为 chat 和 generate，默认值为 generate。
--quality-check: 可选参数，模型生成文本质量检查，如果设置该参数则需要提供SophNet API_KEY。
--save-results: 可选参数，指定该参数后，测试结果将保存至 results_{RANK}.csv 文件中。

使用例子:
1. 生成模式下测试多模态 LLaVA 模型:
test_model.py --model-id /data/llava-v1.6-vicuna-7b/ --max-new-tokens 20 --mode generate

2. 对话模式下测试 LLaMA 模型并保存结果:
python test_model.py --model-id /data/llama-2-7b-chat-hf/ --max-new-tokens=20 --mode chat --save-results

3. 测试多芯并行推理结果:
CHIP_MAP=0,1 torchrun --nproc_per_node 2 --nnodes 1 test_model.py --model-id /data/llama-2-7b-chat-hf/ --max-new-tokens 20 --batch 4 --mode chat --save-results

4. 测试多芯并行推理结果:
API_KEY=XXX torchrun --nproc_per_node 2 --nnodes 1 test_model.py --model-id /data/llama-2-7b-chat-hf/ --max-new-tokens 20 --batch 4 --mode chat --save-results
"""
