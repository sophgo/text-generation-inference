import argparse

from transformers import (
    AutoTokenizer,
)
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
import random
import asyncio
import time


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-id",
        type=str,
        required=True,
        help="The path of the model to load.",
    )
    parser.add_argument(
        "--max-batch-total-tokens",
        type=int,
        default=128 * 1024,
        help="Maximum number of tokens in a batch, defaults to 128k.",
    )
    parser.add_argument(
        "--max-batch-prefill-tokens",
        type=int,
        default=128 * 1024,
        help="Maximum number of tokens to prefill in a batch, defaults to 128k.",
    )
    parser.add_argument(
        "--max-input-tokens",
        type=int,
        default=32 * 1024,
        help="Maximum number of input tokens, defaults to 32k. If set, input will be padded to this length.",
    )
    parser.add_argument(
        "--max-total-tokens",
        type=int,
        default=64 * 1024,
        help="Maximum number of tokens to prefill in a batch, defaults to 64k.",
    )
    parser.add_argument(
        "--max-batch-size",
        type=int,
        default=128,
        help="Maximum batch size, defaults to 128.",
    )
    parser.add_argument(
        "--loop",
        type=int,
        default=10,
        help="Test loop.",
    )

    args = parser.parse_args()

    return args


class TextTools:
    def __init__(self, model_id, padding_side="left", truncation_side="right"):
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            revision=None,
            padding_side=padding_side,
            truncation_side=truncation_side,
            trust_remote_code=False,
        )

    def text2token(self, text):
        return self.tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids

    def token2text(self, tokens):
        return self.tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=True)

    def padding_and_truncation(self, text, max_length):
        padded_tokens = self.tokenizer(
            text,
            padding="max_length",
            max_length=max_length,
            truncation=True,
            return_tensors="pt",
            add_special_tokens=False
        )
        tokens = padded_tokens.input_ids[0]
        return self.token2text(tokens)

class Model:
    def __init__(self):
        self.client = OpenAI(
            base_url=f"http://127.0.0.1:80/v1",
            api_key="-",
            timeout=3600
        )

    def post_request_generate(self, msg, max_tokens=512):
        completion = self.client.completions.create(
            model="tgi",
            prompt=msg,
            max_tokens=max_tokens,
            stream=False
        )
        return completion.choices[0].text

    async def async_test_single(self, input_text, max_tokens):
        generated_text = await asyncio.to_thread(model.post_request_generate, input_text, max_tokens)
        return generated_text


class Params:
    def __init__(self, max_batch_total_tokens, max_batch_prefill_tokens, max_input_tokens, max_total_tokens, max_batch_size):
        self.max_batch_total_tokens = max_batch_total_tokens
        self.max_batch_prefill_tokens = max_batch_prefill_tokens
        self.max_input_tokens = max_input_tokens
        self.max_total_tokens = max_total_tokens
        self.max_batch_size = max_batch_size

        self._generate_dynamic_distributions()

        self.row_repeat = []
        for idx, item in enumerate(self.dist_prob):
            self.row_repeat += [idx] * int(item[2] * 100)
        self.input_repeat = []
        for idx, item in enumerate(self.input_dist):
            self.input_repeat += [idx] * int(item[1] * 100)
        self.output_repeat = []
        for idx, item in enumerate(self.output_dist):
            self.output_repeat += [idx] * int(item[1] * 100)
        self.batch_repeat = []
        for idx, item in enumerate(self.batch_dist):
            self.batch_repeat += [idx] * int(item[1] * 100)

    def _generate_dynamic_distributions(self):
        # input range
        input_ranges = []
        if self.max_input_tokens <= 1024:
            input_ranges = [((5, self.max_input_tokens), 1.0)]
        elif self.max_input_tokens <= 4096:
            input_ranges = [
                ((5, 512), 0.4),
                ((513, 1024), 0.3),
                ((1025, self.max_input_tokens), 0.3)
            ]
        else:
            input_ranges = [
                ((5, 512), 0.3),
                ((513, 1024), 0.25),
                ((1025, 2048), 0.2),
                ((2049, 4096), 0.15),
                ((4097, min(self.max_input_tokens, 32768)), 0.1)
            ]

        # output range
        max_output_tokens = min(self.max_total_tokens - 100, 4096)  # 留出100个token给输入
        if max_output_tokens <= 1024:
            output_ranges = [((5, max_output_tokens), 1.0)]
        elif max_output_tokens <= 2048:
            output_ranges = [
                ((5, 1024), 0.5),
                ((1025, max_output_tokens), 0.5)
            ]
        else:
            output_ranges = [
                ((5, 1024), 0.4),
                ((1025, 2048), 0.35),
                ((2049, max_output_tokens), 0.25)
            ]

        # batch size
        if self.max_batch_size <= 10:
            batch_ranges = [((1, self.max_batch_size), 1.0)]
        elif self.max_batch_size <= 50:
            batch_ranges = [
                ((1, 5), 0.3),
                ((6, 10), 0.4),
                ((11, self.max_batch_size), 0.3)
            ]
        else:
            batch_ranges = [
                ((1, 5), 0.2),
                ((6, 10), 0.3),
                ((11, 20), 0.25),
                ((21, 50), 0.15),
                ((51, min(self.max_batch_size, 128)), 0.1)
            ]

        self.input_dist = input_ranges
        self.output_dist = output_ranges
        self.batch_dist = batch_ranges

        self.dist_prob = [
            # input range, output, probability
            ((0, min(512, self.max_input_tokens)), min(1024, max_output_tokens), 0.4),
            ((256, min(512, self.max_input_tokens)), min(1024, max_output_tokens), 0.4),
            ((512, min(640, self.max_input_tokens)), min(1024, max_output_tokens), 0.2),
        ]

    def rand_gen_(self):
        row_select = random.choice(self.row_repeat)
        input_range, output, _ = self.dist_prob[row_select]
        input_length = random.randint(input_range[0], input_range[1])
        output_length = output
        return input_length, output_length

    def rand_gen(self):
        input_row_select = random.choice(self.input_repeat)
        input_range, _ = self.input_dist[input_row_select]
        input_length = random.randint(input_range[0], input_range[1])
        output_row_select = random.choice(self.output_repeat)
        output_range, _ = self.output_dist[output_row_select]
        output_length = random.randint(output_range[0], output_range[1])
        return input_length, output_length

    def rand_gen_batch(self):
        batch_row_select = random.choice(self.batch_repeat)
        batch_range, _ = self.batch_dist[batch_row_select]
        batch_length = random.randint(batch_range[0], batch_range[1])
        return batch_length

    def gen_batch_param(self):
        batch = self.rand_gen_batch()
        input_tokens = []
        output_tokens = []

        try_idx = 0
        max_tries = 20
        while len(input_tokens) < batch and try_idx < max_tries:
            input_length, output_length = self.rand_gen()

            current_total_input = sum(input_tokens) + input_length
            current_total_output = sum(output_tokens) + output_length
            current_batch_total = current_total_input + current_total_output

            if (
                current_total_input <= self.max_batch_prefill_tokens and
                input_length + output_length <= self.max_total_tokens and
                current_batch_total <= self.max_batch_total_tokens and
                input_length <= self.max_input_tokens and
                len(input_tokens) < self.max_batch_size
            ):
                input_tokens.append(input_length)
                output_tokens.append(output_length)
                try_idx = 0
            else:
                try_idx += 1

        if len(input_tokens) == 0:
            min_input = min(100, self.max_input_tokens)
            min_output = min(50, self.max_total_tokens - min_input)
            if min_input > 0 and min_output > 0:
                input_tokens = [min_input]
                output_tokens = [min_output]
        # print(f"max input_tokens: {max(input_tokens)}")
        print(f"max output_tokens: {max(output_tokens)}, max_total_tokens: {self.max_total_tokens}")
        return batch, input_tokens, output_tokens


async def single_task(batch_input_text, pre_task_text, batch_output_tokens):
    pre_task = asyncio.create_task(model.async_test_single(pre_task_text, 512))
    await asyncio.sleep(0.1)
    tasks = [asyncio.create_task(model.async_test_single(input_text, output_token)) for input_text, output_token in zip(batch_input_text, batch_output_tokens)]
    await asyncio.gather(pre_task, *tasks)


if __name__ == "__main__":

    args = parse_args()
    text_tools = TextTools(args.model_id)
    model = Model()

    try:
        with open("tests/soph_test/dataset/wikipedia/llm_survey.txt", "r") as f:
            text = f.read()
    except FileNotFoundError:
        text = "This is a test text for stress testing. " * 1000
        print("Warning: llm_survey.txt not found, using default text")

    param = Params(
        max_batch_total_tokens=args.max_batch_total_tokens,
        max_batch_prefill_tokens=args.max_batch_prefill_tokens,
        max_input_tokens=args.max_input_tokens,
        max_total_tokens=args.max_total_tokens,
        max_batch_size=args.max_batch_size
    )

    print(f"Generated distributions based on input parameters:")
    print(f"Input distribution: {param.input_dist}")
    print(f"Output distribution: {param.output_dist}")
    print(f"Batch distribution: {param.batch_dist}")

    all_start = time.time()
    for idx in range(args.loop):
        case_start = time.time()
        batch, input_tokens, output_tokens = param.gen_batch_param()
        cur_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        print(f"[{cur_time}]##################### {idx} batch EXP: {batch} vs REL: {len(input_tokens)}:\n{input_tokens=}\n{output_tokens=}")

        batch_input_text = [
            text_tools.padding_and_truncation(
                text, max_length=input_token
            )
            for input_token in input_tokens
        ]

        pretask_text = text_tools.padding_and_truncation(
            text, max_length=args.max_input_tokens
        )

        asyncio.run(single_task(batch_input_text, pretask_text, output_tokens))
        case_end = time.time()
        print(f"case {idx} done, cost: {case_end - case_start:.1f}s")
    all_end = time.time()
    print(f"all done, cost: {all_end - all_start:.1f}s")

'''
这个脚本用于测试TGI API，主要通过生成不同batch、不同长度的输入和输出tokens来评估服务可用性。
主要功能：
- 随机生成不同长度的输入和输出 token，模拟多样化的推理请求。
- 支持批量请求（batch），并可配置最大 batch 大小、最大 token 数等参数。
- 通过连续两阶段发送请求凑到指定 batch size。
- 支持循环多轮测试，便于持续性压力评估。
参数说明（命令行）：
--model-id                  指定加载的模型路径（必填）。
--max-batch-total-tokens    单个 batch 最大 token 总数，默认 128k。
--max-batch-prefill-tokens  单个 batch 最大 prefill token 数，默认 128k。
--max-input-tokens          单条输入最大 token 数，默认 32k。
--max-total-tokens          单个 batch 最大总 token 数，默认 64k。
--max-batch-size            最大 batch 大小，默认 128。
--loop                      测试循环次数，默认 10。
注意事项：
TGI 服务启动时要注意以下环境变量和参数：
环境变量：
KVCACHE_BLOCKS：用于控制 KV 缓存的块数，默认值1k。KVCACHE_BLOCKS >= max-batch-total-tokens * 16。
DEFAULT_GENERATION_LENGTH：默认的生成文本长度，默认值1k。如果max-new-tokens大于该值，请求会被拆分成多个输出长度为DEFAULT_GENERATION_LENGTH的请求。建议DEFAULT_GENERATION_LENGTH >= max-new-tokens。
text-generation-launcher 参数（详情 text-generation-launcher --help ）：
--max-batch-size： 模型推理的最大 batch size
--waiting-served-ratio：请求的等待/服务比例，控制continue batch的时机，建议 > batch size
--max-waiting-tokens：continue batch 最大等待 tokens，建议 > max new tokens
--max-batch-prefill-tokens：最大 batch prefill tokens
--max-batch-total-tokens：最大 batch total tokens
--max-total-tokens：最大 total tokens
--max-input-tokens：最大 input tokens


凑batch原理：
请求发送的时间不可能完全一致，TGI服务端也不会等待一段时间再处理请求，所以根据请求生成的batch size有一定随机性，我们很难让保证模型在推理时凑到我们预期的batch size。
--waiting-served-ratio通过“等待/服务”比例来控制continue batch的时机。我们把这个值设的非常非常大（exp batch），使得等待请求数量特别大时才能凑新的batch，这时候请求池子里有了足够的请求可以凑到我们预期的batch size。
--max-waiting-tokens通过“最大等待tokens”来控制continue batch的时机。我们把这个值设的非常非常大（max new tokens），决定插入新batch后必须要等待现有batch推理一定数量的token后才能插入新batch。
'''
