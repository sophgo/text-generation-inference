#shell run: text-generation-launcher --model-id /data/llava-v1.6-vicuna-7b/
import base64
import os
import sys
import argparse
from text_generation import Client
from loguru import logger
import soph_config
RANK = int(os.environ.get("OMPI_COMM_WORLD_RANK", "0"))
WORLD_SIZE = int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1"))
#os.environ["MASTER_ADDR"] = "0.0.0.0"
#os.environ["MASTER_PORT"] = "3000"
log_file = f"{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}/run_local_{RANK}.log"
if os.path.exists(log_file):
    os.remove(log_file)
logger.add(log_file, level=soph_config.SLOG_LEVEL)

question_list = ['What is shown in this image?', 'Can you tell me a very short story based on the image?']
def get_pic(img_path):
    with open(img_path, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read())
    file_extension = img_path.lower().split('.')[-1]
    img_type = {
        'jpg': 'image/jpeg',
        'jpeg': 'image/jpeg',
        'png': 'image/png',
    }
    mimetype = img_type.get(file_extension)
    if mimetype is None:
        raise ValueError(f"Unsupported image format: {img_path}")
    return f"data:{mimetype};base64,{encoded_string.decode('utf-8')}"

def test_client_llava(url, img_path, question, max_new_tokens):
    #from huggingface_hub import InferenceClient
    endpoint_url = url
    #for larger max_new_tokens request, need to modify the timeout setting for launched client
    time_out_seconds = 60
    client = Client(endpoint_url, timeout = time_out_seconds)
    #A simplified prompt construction to test the inference result.
    #concat_prompt = f"User:![]({get_pic(img_path)}){question} Assistant:"
    #The following line of constructing prompt may be used to get an optimized inference result.
    concat_prompt = f"USER: ![](https://raw.githubusercontent.com/huggingface/text-generation-inference/main/integration-tests/images/chicken_on_money.png){question} ASSISTANT:"
    # concat_prompt = f"A chat between a curious human and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the human's questions. USER: ![]({get_pic(img_path)})\n{question} ASSISTANT:"
    text = client.generate(concat_prompt, max_new_tokens=max_new_tokens).generated_text
    logger.info(f"Generated text: {text}")

def main_client():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', type=str, default="http://0.0.0.0:80/", help='URL of the server')
    parser.add_argument('--image', type=str, default='/data/images/chicken_on_money.png', help='Path to input image. (Supported image formats: png, jpg/jpeg)')
    parser.add_argument('--text', type=str, default=question_list[0], help='Prompt text for the image')
    parser.add_argument('--max_new_tokens', type=int, default=20, help='Max number of tokens to generate')
    args = parser.parse_args()
    test_client_llava(url=args.url, img_path=args.image, question=args.text, max_new_tokens=args.max_new_tokens)

if __name__ == "__main__":
    main_client()