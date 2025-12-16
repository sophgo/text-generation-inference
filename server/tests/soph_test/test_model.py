import argparse
import base64
import os
from datetime import datetime
import time
from dataclasses import dataclass, asdict
from typing import List
from loguru import logger
from abc import abstractmethod
import math
import numpy as np
import torch
import sys
from collections import defaultdict
from enum import Enum
import json
from pathlib import Path
import random

from text_generation_server.models import Model, get_model
from text_generation_server.models.globals import set_adapter_to_index, BLOCK_SIZE
from text_generation_server.pb import generate_pb2
from text_generation_server.models.flash_causal_lm import FlashCausalLMBatch
from transformers.configuration_utils import PretrainedConfig

import soph_config

RANK = int(os.environ.get("LOCAL_RANK", "0"))
WORLD_SIZE = int(os.getenv("WORLD_SIZE", "1"))
MAX_IMG_TOKEN = soph_config.MAX_IMG_TOKEN
ENABLE_PROFILE = soph_config.ENABLE_PROFILE
BOOK_KEEPING = soph_config.PROFILE_BOOK_KEEPING

log_file = f"{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}/run_local_{RANK}.txt"
if os.path.exists(log_file):
    os.remove(log_file)
logger.add(log_file, level=soph_config.SLOG_LEVEL)


CHAT_DATASET_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "dataset", "questions.txt"
)
# GENERATE_DATASET_PATH = os.path.join(
#     os.path.dirname(os.path.abspath(__file__)), "dataset", "wikipedia/llm_survey.txt"
# )
GENERATE_DATASET_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "dataset", "AndersenFairyTales", "Andersen_Fairy_Tales.txt"
)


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

    parser.add_argument(
        "--seed",
        type=int,
        default=1000,
        help="random seed for dataset selection.",
    )

    parser.add_argument(
        "--image-size",
        type=str,
        default=None,
        help="Resize input image to specified size (e.g., 224x224, 448x448). If not set, use original image size."
    )

    args = parser.parse_args()

    if args.mode == "chat" and "--input-length" in sys.argv:
        logger.warning("input tokens will only be truncated but not be padded to input-length when --mode is chat.")
    if args.quality_check and not os.getenv('API_KEY'):
        parser.error("API_KEY must be provide for --quality-check.")

    return args

def collect_meta():
    """
    收集环境信息，包括CPU性能、TPU版本、torch版本和系统环境
    Collect environment information including CPU performance, TPU versions, torch version and system environment
    """
    from uuid import uuid4
    import traceback
    import torch_tpu
    import subprocess
    from torch_tpu.utils.collect_env import (
        get_pretty_env_info,
        pretty_version_info,
        collect_cpu_performance,
    )
    from torch_tpu.tpu.versions import versions

    try:
        torch_version_info = pretty_version_info()
    except Exception as e:
        logger.error(f"Failed to collect torch version info: {e}")
        torch_version_info = traceback.format_exc()

    try:
        # get SN number
        driver = subprocess.check_output("/opt/tpuv7/tpuv7-current/bin/test_tpuv7_manager 0 1", shell=True).decode(
            "utf-8"
        )
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to collect driver version info: {e}")
        driver = traceback.format_exc() + str(e.stdout)+ str(e.stderr)

    return Meta(
        uuid=str(uuid4()),
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        cpu=collect_cpu_performance(),
        tpu=versions(),
        torch=torch_version_info,
        sys_env=dict(os.environ),
        driver=driver,
        tgi={
            "exec_file": os.path.abspath(__file__),
        },
    )

class ReqMode(Enum):
    GENERATE = 0
    CHAT = 1

@dataclass
class Meta:
    uuid: str
    timestamp: str
    cpu: str
    tpu: str
    torch: str
    sys_env: dict
    tgi: dict
    driver: str


@dataclass
class CaseResult:
    @dataclass
    class Benchmark:
        model_id: str
        dtype: str
        batch_size: int
        input_length: int
        max_new_tokens: int
        mode: str
        world_size: int

    @dataclass
    class Performance:
        FTL_ms: float
        TPS: float

    @dataclass
    class Quality:
        score: float = -1.0

    @dataclass
    class Texts:
        text_input: str
        text_generated: str
        real_input_len: int
        real_output_len: int
        text_generated_ids: list

    benchmark: Benchmark
    performance: Performance
    quality: Quality
    inference_data: Texts
    start_time: str
    end_time: str

    def save_csv(self, path):
        import pandas as pd
        df = pd.DataFrame(
            [
                {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "model_id": self.benchmark.model_id,
                    "dtype": self.benchmark.dtype,
                    "batch_size": self.benchmark.batch_size,
                    "input_length": self.benchmark.input_length,
                    "max_new_tokens": self.benchmark.max_new_tokens,
                    "mode": self.benchmark.mode,
                    "text_input": self.inference_data.text_input,
                    "text_generated": self.inference_data.text_generated,
                    "real_input_len": self.inference_data.real_input_len,
                    "real_output_len": self.inference_data.real_output_len,
                    "TP": WORLD_SIZE,
                    "FTL_ms": self.performance.FTL_ms,
                    "TPS": self.performance.TPS,
                    "quality": self.quality.score,
                }
            ]
        )
        df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
        logger.info(f"Results saved to {path}")

    def save_json(self, file_name, detail=False):
        if detail:
            json_data = {
                "schema_version": "v2",
                "benchmark": asdict(self.benchmark),
                "meta": asdict(collect_meta()),
                "performance": asdict(self.performance),
                "quality": asdict(self.quality),
                "data": asdict(self.inference_data),
            }
        else:
            json_data = {
                "FTL_ms": self.performance,
                "TPS": self.performance.TPS,
                "text_input": self.inference_data.text_input,
                "text_generated": self.inference_data.text_generated,
                "real_input_len": self.inference_data.real_input_len,
                "real_output_len": self.inference_data.real_output_len,
                "text_generated_ids": self.inference_data.text_generated_ids,
                "quality": self.quality.score,
                "meta": asdict(collect_meta()),
            }
        Path(file_name).parent.mkdir(parents=True, exist_ok=True)
        assert os.access(Path(file_name).parent, os.W_OK), f"Permission denied: {Path(file_name).parent}"
        with open(file_name, "w", encoding="utf-8") as f:
            json.dump(json_data, f, indent=4, ensure_ascii=False)
        logger.info(f"Results saved to {file_name}")


class RequestGenerator:
    def __init__(self, model):
        self.model = model

    @abstractmethod
    def __gen_test_questions(self, batch_size, chat=False):
        pass

    @abstractmethod
    def gen_batch_pb(self, batch_size, input_length, max_new_tokens):
        pass

    def _gen_pb_batch(self, test_texts, input_length, max_new_tokens):
        batch_pb = generate_pb2.Batch(
            id=1,
            requests=[
                generate_pb2.Request(
                    id=i,
                    inputs=test_text,
                    input_chunks=generate_pb2.Input(
                        chunks=[generate_pb2.InputChunk(text=test_text)],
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
                for i, test_text in enumerate(test_texts)
            ],
            size=len(test_texts),
        )
        return FlashCausalLMBatch.from_pb(
            batch_pb, self.model.tokenizer, self.model.dtype, self.model.device
        )


class RequestChat(RequestGenerator):
    def __init__(self, model):
        super().__init__(model)
        self.model.tokenizer.truncation_side = "left"

    def __gen_test_questions(self, batch_size):
        questions = []
        with open(CHAT_DATASET_PATH, "r", encoding="utf-8") as f:
            dataset_questions = [
                line.strip()
                for line in f.readlines()
                if line.strip() and not line.startswith("#")
            ]
            questions = (
                dataset_questions * (batch_size // len(dataset_questions))
                + dataset_questions[: batch_size % len(dataset_questions)]
            )
        return questions

    def gen_batch_pb(self, batch_size, input_length, max_new_tokens):
        test_text = self.__gen_test_questions(batch_size)
        test_text = [
            self.model.tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False, add_generation_prompt=True)
            for text in test_text
        ]
        return RequestGenerator._gen_pb_batch(
            self, test_text, input_length, max_new_tokens
        )


class RequestVLChat(RequestGenerator):
    def __init__(self, model, image_size=None):
        super().__init__(model)
        self.model.tokenizer.truncation_side = "left"

    def __gen_test_questions(self, batch_size):
        def prepare_image(img_pth, image_size=None):
            if not os.path.exists(img_pth):
                try:
                    import requests as rq

                    os.makedirs(os.path.dirname(img_pth), exist_ok=True)
                    response = rq.get(
                        "https://raw.githubusercontent.com/huggingface/text-generation-inference/main/integration-tests/images/chicken_on_money.png"
                    )
                    response.raise_for_status()
                    with open(img_pth, "wb") as f:
                        f.write(response.content)
                    logger.info(
                        f"Input image does not exist, automatically downloading test image and saved to {img_pth}"
                    )
                except Exception as e:
                    logger.error(f"Failed to download image: {e}")
            if image_size:
                try:
                    from PIL import Image
                    img = Image.open(img_pth)
                    width, height = map(int, image_size.split('x'))
                    img = img.resize((width, height), Image.Resampling.LANCZOS)
                    img.save(img_pth)  # 覆盖原图
                    logger.info(f"Image resized to {width}x{height}")
                except ValueError:
                    logger.warning(f"Invalid image size format: {image_size}. Using original image size.")
                except Exception as e:
                    logger.warning(f"Failed to resize image: {e}. Using original image size.")

        def get_pic(img_pth):
            with open(img_pth, "rb") as image_file:
                encoded_string = base64.b64encode(image_file.read())
            file_extension = img_pth.lower().split(".")[-1]
            img_type = {
                "jpg": "image/jpeg",
                "jpeg": "image/jpeg",
                "png": "image/png",
            }
            mimetype = img_type.get(file_extension)
            if mimetype is None:
                raise ValueError(f"Unsupported image format: {img_pth}")
            return f"data:{mimetype};base64,{encoded_string.decode('utf-8')}"

        image_path = "dataset/images/chicken_on_money.png"
        prepare_image(image_path)
        image_instance = generate_pb2.Image()
        image_instance.data = open(image_path, "rb").read()
        image_instance.mimetype = "image/jpeg"
        question = "What is shown in this image?"
        prompt_header = "A chat between a curious human and an artificial intelligence assistant. \
                        The assistant gives helpful, detailed, and polite answers to the human's questions. USER: ![]("
        image = get_pic(image_path)
        return image_instance, image, prompt_header, question

    def gen_batch_pb(self, batch_size, input_length, max_new_tokens):
        image_instance, image, prompt_header, question = self.__gen_test_questions(
            batch_size
        )
        img_chunk = generate_pb2.InputChunk(image=image_instance)
        txt_head_chunk = generate_pb2.InputChunk(text=prompt_header)
        txt_tail_chunk = generate_pb2.InputChunk(text=question + "ASSISTANT:")
        input_str = f"{prompt_header}{image}){question}ASSISTANT:"
        batch_pb = generate_pb2.Batch(
            id=1,
            requests=[
                generate_pb2.Request(
                    id=i,
                    inputs=input_str,
                    input_chunks=generate_pb2.Input(
                        chunks=[txt_head_chunk, img_chunk, txt_tail_chunk]
                    ),
                    prefill_logprobs=False,
                    truncate=65536,  # set to 65536 to avoid truncation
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
        from text_generation_server.models.vlm_causal_lm import VlmCausalLMBatch

        return VlmCausalLMBatch.from_pb_processor(
            batch_pb,
            self.model.tokenizer,
            self.model.processor,
            self.model.model.config,
            self.model.dtype,
            self.model.device,
        )

def split_string_evenly(s: str, n: int) -> list[str]:
    """
    Splits a string `s` into `n` nearly equal parts.
    Returns a list of strings.

    Example:
    split_string_evenly("abcdefghij", 3)
    -> ['abcd', 'efg', 'hij']
    """
    if n <= 0:
        raise ValueError("Number of parts must be greater than 0")
    if n > len(s):
        return list(s) + [""] * (n - len(s))  # pad with empty strings

    k, m = divmod(len(s), n)  # k = base size, m = remainder
    parts = []
    start = 0
    for i in range(n):
        end = start + k + (1 if i < m else 0)
        parts.append(s[start:end])
        start = end
    return parts

class RequestGenerate(RequestGenerator):
    def __init__(self, model):
        super().__init__(model)
        self.model.tokenizer.truncation_side = "right"

    def __gen_test_questions(self, batch_size, input_length):
        questions = ["" for _ in range(batch_size)]
        from dataset.AndersenFairyTales.AndersenFairyTales import DatasetAndersen
        dataset = DatasetAndersen(GENERATE_DATASET_PATH)
        contents = dataset.get_contents()
        for b_idx in range(batch_size):
            chas_select = random.choices(contents, k=len(contents))
            for cha in chas_select:
                questions[b_idx] += dataset.get_chapter(cha)
                if (
                    self.model.tokenizer(
                        questions[b_idx],
                        padding=False,
                        truncation=False,
                        return_tensors="pt",
                    ).input_ids.shape[1]
                    >= input_length
                ):
                    break
        return questions

    def gen_batch_pb(self, batch_size, input_length, max_new_tokens):
        test_text = self.__gen_test_questions(batch_size, input_length)
        return RequestGenerator._gen_pb_batch(
            self, test_text, input_length, max_new_tokens
        )



class TestModelRunner:
    def __init__(self, model_id, dtype, image_size=None):
        self.model_id = model_id
        self.dtype = dtype
        self.image_size = image_size
        self.model = get_model(
            model_id=self.model_id,
            lora_adapter_ids=[],
            revision=None,
            sharded=False,
            quantize=None,
            speculate=None,
            dtype=self.dtype,
            kv_cache_dtype=None,
            trust_remote_code=False,
            max_input_tokens=None,
        )
        set_adapter_to_index({})

        model_type = PretrainedConfig.get_config_dict(model_id)[0].get("model_type", None)
        self.is_vlm = model_type in ["llava_next", "qwen2_vl", "qwen2_5_vl"]
        if self.is_vlm:
            self.num_block_func = (
                lambda batch, input_length, max_new_tokens: math.ceil(
                    math.ceil(
                        (input_length + max_new_tokens + MAX_IMG_TOKEN) / BLOCK_SIZE
                    )
                    * batch
                    / 1024
                )
                * 1024
            )
        else:
            self.num_block_func = (
                lambda batch, input_length, max_new_tokens: math.ceil(
                    math.ceil((input_length + max_new_tokens) / BLOCK_SIZE)
                    * batch
                    / 1024
                )
                * 1024
            )


    def run_test_case(
        self, batch_size, input_length, max_new_tokens, mode=ReqMode.GENERATE
    ) -> CaseResult:
        start_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        logger.error(
            f"Running test case: batch_size={batch_size}, input_length={input_length}, max_new_tokens={max_new_tokens}, mode={mode}"
        )
        num_blocks = self.num_block_func(batch_size, input_length, max_new_tokens)
        cache_manager = self.model.init_kv_cache(
            num_blocks,
            self.model.num_layers,
            self.model.num_kv_heads,
            self.model.head_size,
            self.model.dtype,
            self.model.device,
        )
        if self.is_vlm:
            request_gen = RequestVLChat(self.model, self.image_size)
        elif mode == ReqMode.CHAT:
            request_gen = RequestChat(self.model)
        else:
            request_gen = RequestGenerate(self.model)

        tpu_graph_enabled = os.environ.get("PYTORCH_TPU_ALLOCATOR")
        profile_starting_token = soph_config.PROFILE_STARTING_TOKEN
        prof = None

        for idx in range(2):
            logger.warning(f'================================ Run iter: {idx if idx else "Warmup"} ================================')
            time_list = []
            generated_text = defaultdict(str)
            generated_ids = {}
            generated_tokens_len = [0 for _ in range(batch_size)]
            next_batch = request_gen.gen_batch_pb(
                batch_size, input_length, max_new_tokens
            )
            real_input_text = {
                i: self.model.tokenizer.decode(tokens)
                for i, tokens in enumerate(next_batch.all_input_ids)
            }
            real_input_tokens_len = [len(b) for b in next_batch.all_input_ids]

            if tpu_graph_enabled:
                max_sq = max(real_input_tokens_len) + max_new_tokens
                self.model.tpu_graph_warmup(batch_size, max_sq, max_sq)

            for i in range(max_new_tokens):
                if idx > 0 and ENABLE_PROFILE and i >= profile_starting_token:
                    torch.ops.my_ops.enable_profile(int(1e6), BOOK_KEEPING)
                if prof is None and soph_config.ENABLE_TORCH_PROFILE and idx > 0 and i >= profile_starting_token:
                    from torch.profiler import profile, ProfilerActivity
                    activities = [ProfilerActivity.CPU]
                    prof = profile(activities=activities)
                    prof.start()

                os.environ["TOKEN_IDX"] = str(i)
                generate_start = time.time_ns()
                generations, next_batch, (forward_ns, decode_ns) = (
                    self.model.generate_token(next_batch)
                )
                generate_end = time.time_ns()
                time_list.append(generate_end - generate_start)
                for generation in generations:
                    generated_text[generation.request_id] += generation.tokens.texts[0]
                    generated_ids.setdefault(generation.request_id, []).extend(
                        generation.tokens.token_ids
                    )
                    generated_tokens_len[generation.request_id] += 1
                logger.info(f"Token {i} {[g.tokens.texts[0] for g in generations]}")
                if not next_batch:
                    break

            real_input_simplified = {
                i: input_text if len(input_text) <= 400 else input_text[:200] + " ... " + input_text[-200:]
                for i, input_text in real_input_text.items()
            }
            logger.info(f"Real input text: {real_input_simplified}")
            for key in generated_text.keys():
                logger.info(f"rank: {RANK}, Batch {key}: {generated_text[key]}")

        FTL_ms = time_list[0] / 1000**2
        TPS = batch_size / np.mean(time_list[1:]) * 1000**3
        logger.warning(
            f"rank: {RANK}, Real input length: {real_input_tokens_len}, real output length: {generated_tokens_len}"
        )
        logger.warning(f"rank: {RANK}, FTL: {FTL_ms:.1f}ms, TPS: {TPS:.1f}")
        if idx > 0 and ENABLE_PROFILE:
            torch.ops.my_ops.disable_profile()
        if prof is not None:
            prof.stop()
            prof.export_chrome_trace(f"profile.trace.rank{RANK}.json")

        end_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        case_result = CaseResult(
            benchmark=CaseResult.Benchmark(
                model_id=self.model_id,
                dtype=str(self.dtype),
                batch_size=batch_size,
                input_length=input_length,
                max_new_tokens=max_new_tokens,
                mode=mode.name,
                world_size=WORLD_SIZE,
            ),
            performance=CaseResult.Performance(
                FTL_ms=FTL_ms,
                TPS=TPS,
            ),
            quality=CaseResult.Quality(),
            inference_data=CaseResult.Texts(
                text_input=real_input_text,
                text_generated=dict(generated_text),
                real_input_len=real_input_tokens_len,
                real_output_len=generated_tokens_len,
                text_generated_ids=dict(generated_ids),
            ),
            start_time=start_time,
            end_time=end_time,
        )

        del cache_manager
        return case_result


if __name__ == "__main__":
    args = parse_args()
    random.seed(args.seed)

    runner = TestModelRunner(args.model_id, args.dtype, args.image_size)

    batch = args.batch
    input_length = args.input_length
    max_new_tokens = args.max_new_tokens
    mode = ReqMode[args.mode.upper()]

    result = runner.run_test_case(batch, input_length, max_new_tokens, mode)

    # logger.info(result)

    if args.save_json:
        if args.save_json.endswith(".json"):
            file_name = args.save_json.replace(".json", f"_{RANK}.json")
        else:
            file_name = f"{args.save_json}_{RANK}.json"
        abs_dir = os.path.dirname(os.path.abspath(args.save_json))
        os.makedirs(abs_dir, exist_ok=True)

        json_data = {
            "schema_version": "v2",
            "benchmark": asdict(result.benchmark),
            "meta": asdict(collect_meta()),
            "performance": asdict(result.performance),
            "quality": asdict(result.quality),
            "data": {
                "text_input": result.inference_data.text_input,
                "text_generated": result.inference_data.text_generated,
                "real_input_len": result.inference_data.real_input_len,
                "real_output_len": result.inference_data.real_output_len,
                "text_generated_ids": result.inference_data.text_generated_ids,
            },
        }

        output_file = os.path.join(abs_dir, file_name)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(json_data, f, ensure_ascii=False, indent=4)
        logger.info(f"Results saved to {output_file}")
    if args.save_results and RANK == 0:
        result.save_csv(f"results_{RANK}.csv")
