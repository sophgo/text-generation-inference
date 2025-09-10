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
from collections import defaultdict
from enum import Enum
import json

from text_generation_server.models import Model, get_model
from text_generation_server.models.globals import set_adapter_to_index, BLOCK_SIZE
from text_generation_server.pb import generate_pb2
from text_generation_server.models.flash_causal_lm import FlashCausalLMBatch
from transformers.configuration_utils import PretrainedConfig


import soph_config
from tests.soph_test.test_model import *


RANK = int(os.environ.get("LOCAL_RANK", "0"))
WORLD_SIZE = int(os.getenv("WORLD_SIZE", "1"))
MAX_IMG_TOKEN = soph_config.MAX_IMG_TOKEN
ENABLE_PROFILE = soph_config.ENABLE_PROFILE
BOOK_KEEPING = soph_config.PROFILE_BOOK_KEEPING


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
    parser.add_argument(
        "--cases",
        type=str,
        required=True,
        help="Test cases in JSON format",
    )
    parser.add_argument(
        "--save-json",
        type=str,
        default=None,
        help="The path to save the JSON results.",
    )
    return parser.parse_args()



@dataclass
class Results:
    schema_version: str
    meta: Meta
    case_results: List[CaseResult]

    def save_json(self, path):
        """
        filename: {batch}_{input_length}_{max_new_tokens}_{mode}_{RANK}.json
        """
        if path.endswith(".json"):
            file_name = path.replace(".json", f"_{RANK}.json")
        else:
            file_name = f"{path}_{RANK}.json"

        abs_dir = os.path.dirname(os.path.abspath(path))
        os.makedirs(abs_dir, exist_ok=True)

        path = os.path.join(abs_dir, file_name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=4)
        logger.info(f"Results saved to {path}")

    def save_csv(self, path):
        pass



if __name__ == "__main__":
    args = parse_args()
    logger.info(f"Args: {args}")
    test_cases = json.loads(args.cases)
    logger.error(f"Test cases: {test_cases}")

    results = Results(
        schema_version="v2",
        meta=collect_meta(),
        case_results=[],
    )
    runner = TestModelRunner(args.model_id, args.dtype)

    for case in test_cases:
        logger.error(f"case: {case}")
        batch = case.get("batch_size", 1)
        input_length = case.get("input_length", 128)
        max_new_tokens = case.get("max_new_tokens", 128)
        mode = ReqMode[case.get("mode", "GENERATE").upper()]
        case_result = runner.run_test_case(batch, input_length, max_new_tokens, mode)
        results.case_results.append(case_result)
    if args.save_json:
        results.save_json(args.save_json)


'''
cases example:
[
    {
        "batch": 1,
        "input_length": 5,
        "max_new_tokens": 5,
        "mode": "generate"
    },
    {
        "batch": 2,
        "input_length": 10,
        "max_new_tokens": 10,
        "mode": "generate"
    },
    {
        "batch": 3,
        "input_length": 15,
        "max_new_tokens": 15,
        "mode": "chat"
    }
]
'''
