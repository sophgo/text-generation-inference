import argparse

from transformers import (
    AutoTokenizer,
)
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
import random
import asyncio

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-id",
        type=str,
        required=True,
        help="The path of the model to load.",
    )
    parser.add_argument(
        "--input-tokens",
        type=int,
        default=32 * 1024,
        help="Number of input tokens, defaults to 32k. If set, input will be padded to this length.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=4 * 1024,
        help="Maximum number of tokens to prefill in a batch, defaults to 4k.",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=128,
        help="batch size, defaults to 128.",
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
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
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
            api_key="-"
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


async def single_task(batch_input_text, pre_task_text, batch_output_tokens):
    pre_task = asyncio.create_task(model.async_test_single(pre_task_text, batch_output_tokens[0]))
    await asyncio.sleep(0.1)
    tasks = [asyncio.create_task(model.async_test_single(input_text, output_token)) for input_text, output_token in zip(batch_input_text, batch_output_tokens)]
    await asyncio.gather(pre_task, *tasks)


if __name__ == "__main__":

    args = parse_args()
    text_tools = TextTools(args.model_id)
    model = Model()
    with open("tests/soph_test/dataset/wikipedia/llm_survey.txt", "r") as f:
        text = f.read()

    batch, input_tokens, output_tokens = args.batch, [args.input_tokens] * args.batch, [args.max_new_tokens] * args.batch
    print(f"##################### batch EXP: {batch} vs REL: {len(input_tokens)}:\n{input_tokens=}\n{output_tokens=}")

    batch_input_text = [
        text_tools.padding_and_truncation(
            text, max_length=input_token
        )
        for input_token in input_tokens
    ]
    pretask_text = text_tools.padding_and_truncation(
        text, max_length=args.input_tokens
    )

    asyncio.run(single_task(batch_input_text, pretask_text, output_tokens))


'''
这个脚本用于测试TGI API，主要指定batch、不同长度的输入和输出tokens来评估服务可用性。
主要功能：
- 通过连续两阶段发送请求凑到指定 batch size。
参数说明（命令行）：
--model-id                  指定加载的模型路径（必填）。
--input-tokens              输入 tokens 数量，默认 32k。如果设置，则输入会被填充到该长度。
--max-new-tokens            最大生成 tokens 数量，
--batch                     指定 batch size，默认 128。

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