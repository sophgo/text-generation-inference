import argparse
import sys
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
        help="Test file in JSON format",
    )
    parser.add_argument(
        "--save-json",
        type=str,
        default=None,
        help="The path to save the JSON results.",
    )
    parser.add_argument(
        "--resume",
        action='store_true',
        help="Whether to resume from the last unfinished case.",
    )
    return parser.parse_args()


@dataclass
class Results:
    schema_version: str
    meta: Meta
    case_results: List[CaseResult]

    def save_json(self, path):
        abs_dir = os.path.dirname(os.path.abspath(path))
        os.makedirs(abs_dir, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=4)
        logger.info(f"Results saved to {path}")

    @staticmethod
    def from_json(path):
        if not os.path.exists(path):
            res = Results(
                schema_version="v2",
                meta=collect_meta(),
                case_results=[],
            )
            res.save_json(path)
            return res
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        meta = Meta(**data["meta"])
        case_results = [CaseResult(**cr) for cr in data["case_results"]]
        return Results(
            schema_version=data["schema_version"],
            meta=meta,
            case_results=case_results,
        )

class RunRecords:
    def __init__(self, record_pth, resume=False):
        self.record_pth = record_pth
        abs_dir = os.path.dirname(os.path.abspath(record_pth))
        os.makedirs(abs_dir, exist_ok=True)
        if not (resume and os.path.exists(record_pth)):
            json.dump([], open(record_pth, "w", encoding="utf-8"), ensure_ascii=False, indent=4)

    def record(self, case:dict):
        item = "_".join([f"{k}_{v}" for k, v in case.items()])
        records = json.load(open(self.record_pth, "r", encoding="utf-8"))
        records.append(item)
        json.dump(records, open(self.record_pth, "w", encoding="utf-8"), ensure_ascii=False, indent=4)

    def is_recorded(self, case:dict):
        item = "_".join([f"{k}_{v}" for k, v in case.items()])
        records = json.load(open(self.record_pth, "r", encoding="utf-8"))
        logger.error(f"records: {records}, item: {item}")
        return item in records


if __name__ == "__main__":
    args = parse_args()
    logger.info(f"Args: {args}")
    result_pth = args.save_json
    if result_pth:
        if result_pth.endswith(".json"):
            result_pth = result_pth.replace(".json", f"_{RANK}.json")
        else:
            result_pth = f"{result_pth}_{RANK}.json"

    test_cases = json.load(open(args.cases, "r", encoding="utf-8"))
    logger.error(f"Test cases: {test_cases}")

    results = (
        Results.from_json(result_pth)
        if args.resume and result_pth
        else Results(
            schema_version="v2",
            meta=collect_meta(),
            case_results=[],
        )
    )
    runner = TestModelRunner(args.model_id, args.dtype)
    run_records = RunRecords(os.path.join(os.path.dirname(os.path.abspath(args.cases)), f"run_records_{RANK}.json"), resume=args.resume)

    for case in test_cases:
        logger.error(f"case: {case}")
        if args.resume and run_records.is_recorded(case):
            logger.warning(f"Case {case} already recorded, skip.")
            continue
        run_records.record(case)
        batch = case["batch_size"]
        input_length = case["input_length"]
        max_new_tokens = case["max_new_tokens"]
        mode = ReqMode[case["mode"].upper()]

        case_start_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        logger.info(
            f"Starting case at {case_start_time}: batch={batch}, input_length={input_length}, max_new_tokens={max_new_tokens}, mode={mode}"
        )

        case_result = runner.run_test_case(batch, input_length, max_new_tokens, mode)

        case_end_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        logger.info(
            f"Completed case at {case_end_time}: batch={batch}, input_length={input_length}, max_new_tokens={max_new_tokens}, mode={mode}"
        )

        results.case_results.append(case_result)
        if result_pth:
            results.save_json(result_pth)


"""
cases example:
[
    {
        "batch_size": 1,
        "input_length": 5,
        "max_new_tokens": 5,
        "mode": "generate"
    },
    {
        "batch_size": 2,
        "input_length": 10,
        "max_new_tokens": 10,
        "mode": "generate"
    },
    {
        "batch_size": 3,
        "input_length": 15,
        "max_new_tokens": 15,
        "mode": "chat"
    }
]
"""
