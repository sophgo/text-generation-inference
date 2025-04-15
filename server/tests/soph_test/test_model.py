import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed
import logging
import os, time
import numpy as np
import math
# import sccl
import sys
import argparse
from text_generation_server.pb import generate_pb2
from text_generation_server.models.flash_causal_lm import FlashCausalLMBatch
from text_generation_server.models import Model, get_model
from text_generation_server.utils.adapter import AdapterParameters
from text_generation_server.models.globals import set_adapter_to_index, BLOCK_SIZE
import soph_config
from loguru import logger
import pandas as pd
from datetime import datetime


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
        default=0,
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
        help="Mode to run in chat or generation",
    )

    parser.add_argument(
        "--save-results",
        action='store_true',
        help="Store test results to excel."
    )

    return parser.parse_args()


def load_test_data(file_path):
    data_pth = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset', file_path)
    data = None
    with open(data_pth, 'r') as f:
        data = f.read()
    return data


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
        trust_remote_code=False,
        max_input_tokens=max(max_input_length, 128),
    )
    set_adapter_to_index({})
    return model

def init_kvcache(model, max_batch_size, max_input_length, max_new_tokens):
    cache_manager = model.init_kv_cache(
        math.ceil(math.ceil((max_input_length + max_new_tokens) / BLOCK_SIZE) * max_batch_size / 1024) * 1024,
        model.num_layers,
        model.num_kv_heads,
        model.head_size,
        model.dtype,
        model.device,
    )
    return cache_manager


def gen_test_batch(
    batch_size, input_length, max_new_tokens, tokenizer, dtype, device, chat=False
):
    def gen_batch_pb(batch_size):
        return generate_pb2.Batch(
            id=1,
            requests=[
                generate_pb2.Request(
                    id=i,
                    prefill_logprobs=False,
                    truncate=65536,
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

    def batch_tokenize(texts, input_length, chat: False):
        if chat:
            template_length = len(
                tokenizer.apply_chat_template(
                    chat_message_template(""),
                    padding=True,
                    return_token_type_ids=False,
                    truncation=False,
                )
            )
            # Truncate question text to fit within input_length after accounting for template. there may be a slight error.
            return [
                tokenizer.apply_chat_template(
                    chat_message_template(
                        tokenizer.decode(
                            tokenizer(
                                req,
                                padding=True,
                                return_token_type_ids=False,
                                truncation=True,
                                max_length=input_length-template_length,
                            )["input_ids"]
                        )
                    ),
                    tokenize=True,
                    add_generation_prompt=True,
                    truncation=False,
                )
                for req in texts
            ]
        else:
            return [
                tokenizer(
                    req,
                    padding=True,
                    return_token_type_ids=False,
                    truncation=True,
                    max_length=input_length,
                )["input_ids"]
                for req in texts
            ]

    def chat_message_template(question):
        return [
            {
                "role": "system",
                "content": "You are a helpful assistant.",
            },
            {"role": "user", "content": f"{question}"},
        ]

    def gen_test_case(batch_size, input_length, chat: False):
        question, prefix = "", ""
        if chat:
            if input_length < 32:
                question = load_test_data("default/deep_learning.txt")
            else:
                question = load_test_data("wikipedia/llm_introduction.txt")
                prefix = "The following is a page from Wikipedia. Please summarize it. "
            return [
                f"{prefix}{question}" for _ in range(batch_size)
            ]
        else:
            if input_length < 32:
                question = load_test_data("default/deep_learning.txt")
            else:
                question = load_test_data("wikipedia/llm_introduction.txt")
            return [question for _ in range(batch_size)]

    batch_pb = gen_batch_pb(batch_size)
    test_text = gen_test_case(batch_size, input_length, chat)
    tokenizer.truncation_side = "right"
    batch_tokenized_inputs = batch_tokenize(test_text, input_length, chat)
    return FlashCausalLMBatch.from_tokenized(
        batch_pb, tokenizer, batch_tokenized_inputs, dtype, device
    )


def test_whole_model(
    model_id, dtype, batch, input_length, max_new_tokens, chat:False
):
    model = setup_model(
        model_id=model_id,
        dtype=dtype,
        max_input_length=input_length,
    )
    for repeat_i in range(2):
        logger.warning(f'================================ repeat: {repeat_i} ================================')
        cache_manager = init_kvcache(model, batch, input_length, max_new_tokens)

        next_batch = gen_test_batch(
            batch, input_length, max_new_tokens, model.tokenizer, model.dtype, model.device, chat
        )

        input_text = {i: model.tokenizer.decode(tokens) for i, tokens in enumerate(next_batch.all_input_ids)}
        input_tokens_len = [len(b) for b in next_batch.all_input_ids]

        generated_text = {}
        time_list = []
        generated_tokens_len = [0 for _ in range(batch)]
        any_finished = False
        for i in range(max_new_tokens):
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
                generated_tokens_len[generation.request_id] += 1
                if generation.generated_text:
                    any_finished = True
            logger.info(f"Token {i} {[g.tokens.texts[0] for g in generations]}")
            if any_finished:
                break

        for key in generated_text.keys():
            logger.info(f"Batch {key}: {generated_text[key]}")

    FTL_ms = time_list[0] / 1000**2
    TPS = batch / np.mean(time_list[1:]) * 1000**3

    logger.warning(
        f"Real input length: {input_tokens_len}, real output length: {generated_tokens_len}"
    )
    logger.warning(
        f"FTL: {FTL_ms:.1f}ms, TPS: {TPS:.1f}"
    )

    del cache_manager
    logger.info(f"-----------------------------")

    return input_text, generated_text, FTL_ms, TPS


if __name__ == '__main__':
    args = parse_args()
    logger.warning(f'ARGS: {args}')
    input_text, generated_text, FTL_ms, TPS = test_whole_model(
        model_id=args.model_id,
        dtype=args.dtype,
        batch=args.batch,
        input_length=args.input_length,
        max_new_tokens=args.max_new_tokens,
        chat=args.mode=='chat'
    )
    if args.save_results:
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
                    'text_generated': generated_text,
                    "FTL_ms": FTL_ms,
                    "TPS": TPS,
                }
            ]
        )
        output_file = f'results_{soph_config.RANK}.csv'
        df.to_csv(output_file, mode='a', header=not os.path.exists(output_file), index=False)
        logger.info(f"Results saved to {output_file}")
