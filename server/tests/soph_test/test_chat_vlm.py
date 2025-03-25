from huggingface_hub import InferenceClient
import  requests
import base64
from loguru import logger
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

url = "http://localhost:80/v1/chat/completions"
data = {
    "model": "tgi",
    "messages": [
        {
            "role": "user",
            # "content": f"What is shown in this image?\n![](https://raw.githubusercontent.com/huggingface/text-generation-inference/main/integration-tests/images/chicken_on_money.png)"
            # "content": f"What is shown in this image?\n![]({get_pic('/data/images/chicken_on_money.png')}"
             "content": [
                {"type": "text", "text": "What is shown in this image?"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "https://raw.githubusercontent.com/huggingface/text-generation-inference/main/integration-tests/images/chicken_on_money.png"
                        # "url": get_pic('/data/images/chicken_on_money.png')
                    },
                }        
            ],
        }
    ],
    "stream": False,
    "max_tokens": 20,
    "seed": 42,
}

response = requests.post(url, json=data)
# print("Raw response:", response.text)

try:
    # print(response.json())
    generated_text = response.json()['choices'][0]['message']['content']
    logger.info(f"Generated text: {generated_text}")
    # print("Response content:", response.json()['choices'][0])
except requests.exceptions.JSONDecodeError:
    print("Error: Server returned invalid JSON response")
    print("Status code:", response.status_code)