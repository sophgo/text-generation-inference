## 项目介绍

本项目基于 [TGI v3.2.0](https://github.com/huggingface/text-generation-inference/releases/tag/v3.2.0)，支持在 Sophon TPU SG2260 上运行 Llama, Qwen 等主流大语言模型。

### Release 地址

TGI项目代码、docker镜像、主要模型权重/数据集等资源在 FTP 服务器上存放路径：
`ftp://172.28.141.89/LLMs/text-generation-inference`

### TGI模型支持列表

| 模型名称      | 权重类型    | 模型链接     |
|---------------|-------------|------------|
| Llama2-7B     | FP16        | [Llama2-7B](https://huggingface.co/meta-llama/Llama-2-7b-hf) |
| Llama2-7B     | w4a16       | [Llama-2-7B-Chat-GPTQ](https://huggingface.co/TheBloke/Llama-2-7B-Chat-GPTQ) |
| Llama3.1-8B   | w4a16       | [Llama3.1-8B](https://huggingface.co/meta-llama/Llama-3.1-8b) |
| Llama3.1-70B  | FP16        | [Llama3.1-70B](https://huggingface.co/meta-llama/Llama-3.1-70b) |
| Llama3.1-70B  | w4a16       | [Llama-3.1-70B-Instruct-int4-auto-gptq](https://huggingface.co/sofya-ai/Meta-Llama-3.1-70B-Instruct-int4-auto-gptq) |
| Qwen2-7B      | BF16       | [Qwen2-7B](https://huggingface.co/Qwen/Qwen2-7B) |
| Qwen2-7B      | w4a16       | [Qwen2-7B](https://huggingface.co/Qwen/Qwen2-7B-Instruct-GPTQ-Int4) |
| Qwen2-57B-A14B  | BF16      | [Qwen2-57B-A14B-Instruct](https://huggingface.co/Qwen/Qwen2-57B-A14B-Instruct) |
| Qwen2-72B     | w4a16       | [Qwen2-72B](https://huggingface.co/Qwen/Qwen2-72B) |
| Qwen2.5-14B   | BF16        | [Qwen2.5-14B](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct) |
| QwQ-32B       | BF16        | [QwQ-32B](https://huggingface.co/Qwen/QwQ-32B) |
| QwQ-32B       | w4a16       | [QwQ-32B-AWQ](https://huggingface.co/Qwen/QwQ-32B-AWQ) |
| LLaVa-Next 7B | BF16        | [llava-v1.6-vicuna-7b](https://huggingface.co/liuhaotian/llava-v1.6-vicuna-7b) |
| LLaVa-Next 13B| BF16        | [llava-v1.6-vicuna-13b-hf](https://huggingface.co/llava-hf/llava-v1.6-vicuna-13b-hf) |
| Qwen2.5-VL 7B | BF16        | [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) |

**注释**：
- `FP16` 和 `BF16` 均为16位浮点数格式，但具体编码方式不同。
- `w4a16`: 表示权重为4位量化，激活值为16位量化。

## 项目环境搭建

### 准备模型权重

从[Hugging Face](https://huggingface.co/models)、[ModelScope](https://modelscope.cn/models)、[gitee AI](https://ai.gitee.com/models) 等社区下载模型权重到本地。

> *注意*：对于量化模型，我们会在初次运行该模型时对模型权重进行重排处理，处理后的模型保存在`/data/.reorder_cache/<MODEL_NAME>`中。由于版本的升级，权重处理逻辑可能会发生改变，因此在更新TGI版本时应该删除重排的权重文件目录以便于重新生成。

### Docker环境

#### X86 平台

从 FTP 服务器上`LLMs/text-generation-inference/daily_build/latest_release` 目录下拉取docker镜像并加载：

```shell
bunzip2 -c docker-soph_tgi-<TAG>.tar.bz2 | docker load
```

（可选）如有需要可以手动编译docker镜像

```shell
docker build -t soph_tgi:3.1.0-slim -f Dockerfile_sophon_slim .
```

#### RISC-V 平台

从 FTP 服务器上`LLMs/text-generation-inference/daily_build/latest_release` 目录下拉取docker镜像并加载：

```shell
bunzip2 -c docker-soph_tgi_riscv-<TAG>.tar.bz2 | docker load
```

（可选）如有需要可以手动编译docker镜像

```shell
docker build -t soph_tgi_riscv:3.1.0 -f Dockerfile_riscv .
```

### 驱动及Runtime环境

#### X86 平台

驱动和运行时软件包在 FTP 服务器`ftp://172.28.141.89/sg2260/tpuv7-runtime/`对应目录的`PCIe/x86_6/`下，下载和安装即可。

以  `1.1.3` 版本为例，下载的文件如下：
```shell
tpuv7-driver_1.1.3_amd64.deb
tpuv7-runtime_1.1.3_amd64.deb
tpuv7-runtime-dev_1.1.3_amd64.deb
```
对应安装命令：
```shell
dpkg -i tpuv7-driver_1.1.3_amd64.deb
dpkg -i tpuv7-runtime_1.1.3_amd64.deb
dpkg -i tpuv7-runtime-dev_1.1.3_amd64.deb
```
安装完成后，可执行`tpu-smi` 命令查看芯片状态。

关于 TPUV7-RUNTIME 详细说明参见 FTP 服务器`/sg2260/tpuv7-runtime/daily_build/latest_release/Doc/` 目录下《TPUV7-RUNTIME快速入门指南.pdf》。

#### RISC-V 平台

驱动和运行时软件包在 FTP 服务器`ftp://172.28.141.89/sg2260/tpuv7-runtime/`对应目录的`PCIe/riscv64/`下，下载和安装即可。

以  `1.1.3` 版本为例，下载的文件如下：
```shell
tpuv7-driver_1.1.3_riscv64.rpm
tpuv7-runtime_1.1.3_riscv64.rpm
tpuv7-runtime-dev_1.1.3_riscv64.rpm
```
对应安装命令：
```shell
rpm -i tpuv7-driver_1.1.3_riscv64.rpm
rpm -i tpuv7-runtime_1.1.3_riscv64.rpm
rpm -i tpuv7-runtime-dev_1.1.3_riscv64.rpm
```
安装完成后，可执行`tpu-smi` 命令查看芯片状态。

关于 TPUV7-RUNTIME 详细说明参见 FTP 服务器`/sg2260/tpuv7-runtime/daily_build/latest_release/Doc/` 目录下《TPUV7-RUNTIME快速入门指南.pdf》。

### docker 启动模型推理服务

docker 启动模型推理服务，将`模型权重`、`运行时目录`和`device`映射到docker容器中

#### Cmodel 推理


```shell
docker run --privileged -td --restart always \
  --name <CONTAINER_NAME> \
  --shm-size 1g \
  -p 8080:80 \
  -v <DATA_PATH>:/data/llama-2-7b-chat-hf \
  -v /opt/tpuv7:/opt/tpuv7 \
  soph_tgi:3.1.0-slim \
  --model-id /data/llama-2-7b-chat-hf
```

说明：
1. Cmodel模式下无需映射device，但需要映射 Runtime 目录。
2. `CMODEL_FAST_EXEC=1` 环境变量可以指定是否用oneDNN加速Cmodel推理。
3. RISC-V平台下，需要指定image为soph_tgi_riscv:3.1.0

#### Device 推理

```shell
docker run --privileged -td --restart always \
  --name <CONTAINER_NAME> \
  --shm-size 1g \
  -p 8080:80 \
  -v /dev/:/dev/ \
  -v <DATA_PATH>:/data \
  -v /opt/tpuv7:/opt/tpuv7 \
  soph_tgi:3.1.0-slim \
  --model-id /data/llama-2-7b-chat-hf \
  --num-shard <SHARD_NUM>
```

说明：
1. Device推理时需要将device和runtime目录映射到docker容器内。
2. c2c topo默认顺序为`0,1,2,3,4,5,6,7`，若实际topo和默认topo不一致，需要在创建docker时添加CHIP_MAP环境变量，如`-e CHIP_MAP=x,x,x,x`
3. `SHARD_NUM` 表示使用并行推理的芯片数量，目前在llama2-7b上测试过单芯，在llama2-7b上测试过双芯
4. SOC模式时，不要设置`SHARD_NUM`和`CHIP_MAP`
3. RISC-V平台下，需要指定image为soph_tgi_riscv:3.1.0

`DEFAULT_GENERATION_LENGTH` 环境变量说明：该环境变量控制 output tokens 被切分的大小，默认值1024。通过API请求测试性能时建议将该值设置为>=max-new-tokens。


docker容器创建后将自动启动TGI服务，在服务启动成功后可向服务器发送POST请求

#### 日志
TGI服务启动成功后会在`logs/sophlog_0.log`文件中记录推理过程的日志信息,可通过如下形式查看:

```shell
docker exec <CONTAINER_NAME> tail -f logs/sophlog_0.log
```

## 发送推理请求

### 生成模式

按如下格式向前文中映射的端口发送POST请求：

```shell
curl 127.0.0.1:8080/generate \
  -X POST \
  -d '{"inputs":"What is Deep Learning?","parameters":{"max_new_tokens":20}}' \
  -H 'Content-Type: application/json'
```

其中，可以设置最大生成token数量 `max_new_tokens`

### Chat模式

按如下格式向前文中映射的端口发送POST请求：

```shell
curl localhost:8080/v1/chat/completions \
    -X POST \
    -d '{
  "model": "tgi",
  "messages": [
    {
      "role": "system",
      "content": "You are a helpful assistant."
    },
    {
      "role": "user",
      "content": "What is deep learning?"
    }
  ],
  "stream": true,
  "max_tokens": 20
}' \
    -H 'Content-Type: application/json'
```

### 随机性参数

[TGI API](https://huggingface.github.io/text-generation-inference/#/)的API请求中，有些随机性参数可以用来控制生成文本的多样性，目前的支持情况如下：
`/v1/chat/completions`支持`frequency_penalty`, `presence_penalty`, `temperature`, `top_p`。
`/v1/completions`支持`frequency_penalty`, `repetition_penalty`, `temperature`, `top_p`。
以`/v1/chat/completions`为例，参考请求可为：
```shell
curl http://localhost:18092/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "max_tokens": 50,
    "messages": [
      {
        "role": "user",
        "content": "What is Deep Learning?"
      }
    ],
    "model": "DeepSeek-V3",
    "top_p": 0.8,
    "temperature": 0.35,
    "frequency_penalty": 1.1,
    "presence_penalty": 1.1,
    "stream": true
  }'
```

## 单测/性能测试

我们提供简单的python单测脚本测试模型推理性能，该模式需要以交互模式进入docker容器后在容器内执行。
单测脚本将会给出两次`FTL`和`TPS`性能数据，第一次为`Warmup`，第二次为真实推理性能。


### 单测环境配置

1. 启动docker容器：

    ```shell
    docker run --privileged -itd --restart always \
              --name <CONTAINER_NAME> \
              --shm-size 1g \
              -p 8080:80 \
              -v $(pwd):/workspace \
              -v /dev/:/dev/ \
              -v <DATA_PATH>:/data \
              -v /opt/tpuv7:/opt/tpuv7 \
              --entrypoint /bin/bash \
              soph_tgi:3.2.0-slim
    ```

    说明：RISC-V平台下，需要指定image为soph_tgi_riscv:3.1.0

2. 进入docker容器，进入`/usr/src/server`目录并初始化环境：

    ```shell
    docker exec -it <CONTAINER_NAME> bash
    cd /usr/src/server
    source soph_envsetup.sh
    ```
3. (可选) 卸载容器中已有的 TGI, 替换为本地代码：

    ```shell
    uv pip uninstall text-generation-server
    export PYTHONPATH=/workspace/text-generation-inference/server
    ```

### test_model.py 单测脚本使用说明

`tests/soph_test/test_model.py`脚本用于测试SOPH TGI内LLM推理性能，相关参数如下：
  - --model-id: 必需参数，指定要加载的模型的路径。
  - --dtype: 可选参数，指定强制加载的模型的数据类型，可选值为 float16 和 bfloat16, 默认按模型本身配置数据类型加载。
  - --batch: 可选参数，默认构造单测批次为1。
  - --input-length: 可选参数，若指定，输入token将被填充为该长度。
  - --max-new-tokens: 可选参数，指定要生成的最大token数，默认值为 128。
  - --mode: 可选参数，指定运行模式，可选值为 chat 和 generate，默认值为 generate。
  - --save-results: 可选参数，指定该参数后，测试结果将保存至 results_RANK.csv 文件中。

#### 对话模式下测试 LLaMA-7B 模型并保存结果:

  ```shell
  python tests/soph_test/test_model.py --model-id /data/llama-2-7b-chat-hf/ --max-new-tokens=20 --mode chat --save-results
  ```

#### 生成模式下测试多模态 LLaVA-Next 模型:

  ```shell
  python tests/soph_test/test_model.py --model-id /data/llava-v1.6-vicuna-7b/ --max-new-tokens=20 --mode generate
  ```

#### 测试多芯并行推理结果:

  ```shell
  CHIP_MAP=0,1 torchrun --nproc_per_node 2 --nnodes 1 test_model.py --model-id /data/llama-2-7b-chat-hf/ --max-new-tokens 20 --batch 4 --mode chat --save-results
  ```

  CHIP_MAP=0,1：环境变量CHIP_MAP用于指定分布式推理需要使用的芯片编号。

  torchrun为PyTorch 提供的分布式启动工具，相关参数含义如下：
  - --nproc_per_node 2：指定每个节点上启动的进程数目。
  - --nnodes 1：指定分布式训练或推理的节点数量。

### 测试Llama2-7b/Qwen2-7b模型推理性能

#### 测试Llama2-7b推理性能

```shell
CONTEXT_LEN=4096 DECODE_TOKEN_LEN=32 python tests/soph_test/test_whole_model.py --model llama2-7b --quantize gptq --batch 8
```

#### Qwen2-7b推理性能

```shell
CONTEXT_LEN=4096 DECODE_TOKEN_LEN=32 python tests/soph_test/test_whole_model.py --model qwen2-7b --quantize gptq --batch 8
```

> 可通过`CONTEXT_LEN`指定上下文长度，通过`DECODE_TOKEN_LEN`指定最大生成的token数量。

### 测试Llama2-70b/Qwen2-72b模型推理性能

#### 测试Llama2-70b推理性能

```shell
CONTEXT_LEN=1024 DECODE_TOKEN_LEN=32 torchrun --nproc_per_node 2 --nnodes 1 tests/soph_test/test_whole_parallel.py --model llama2-70b --batch 16
```

#### Qwen2-72b推理性能

```shell
CONTEXT_LEN=512 DECODE_TOKEN_LEN=32 torchrun --nproc_per_node 2 --nnodes 1 tests/soph_test/test_whole_parallel.py --model qwen2-72b --quantize gptq --batch 16
```


### 测试[LLaVa-Next (1.6)，Qwen2.5-VL] 模型推理性能
#### 测试输入准备
1. 准备模型权重
下载模型权重并放置于docker内目录`/data/`下: [llava-v1.6-vicuna-7b](https://huggingface.co/liuhaotian/llava-v1.6-vicuna-7b), [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)
2. 准备输入图片

#### 通过单测脚本测试LLaVa-Next/QWen2.5-VL推理性能

1. 测试单芯性能：

    快速测试：
    ```python
    python tests/soph_test/test_whole_vlm.py /data/llava-v1.6-vicuna-7b
    python tests/soph_test/test_whole_vlm.py /data/Qwen2.5-VL-7B-Instruct
    ```

    如需指定运行芯片， 模型/输入路径，生成文本长度，测试batch数目等参数，可参考以下样例：

    ```python
    CHIP_MAP=1 DECODE_TOKEN_LEN=20 python tests/soph_test/test_whole_vlm.py --model-id /data/llava-v1.6-vicuna-7b  --image /data/images/chicken_on_money.png --batch 8
    ```
    如未通过`--image`指定本地输入图片，将使用默认测试图片。
2. 测试单卡双芯上推理性能
    ```python
    CHIP_MAP=0,1 torchrun --nproc_per_node 2 --nnodes 1 tests/soph_test/test_whole_vlm.py --model-id /data/llava-v1.6-vicuna-7b --batch 4
    ```

#### 通过text-generation-launcher启动LLaVa-Next/QWen2.5-VL推理
1. 启动推理服务器
    在TGI docker中启动推理服务器：

    ```shell
    text-generation-launcher --model-id /data/llava-v1.6-vicuna-7b/  --hostname 0.0.0.0 -p 80
    text-generation-launcher --model-id /data/Qwen2.5-VL-7B-Instruct --hostname 0.0.0.0 -p 80 --max-batch-prefill-tokens 14999 --max-total-tokens 15000
    ```
2. 发送推理请求

    向前文中映射的端口发起服务请求。

    以下示例需要**text-generation**库, 可以通过pip安装：`pip install text-generation`。然后运行：


    ```shell
    cd /usr/src/server
    python tests/soph_test/test_client_llava.py --max_new_tokens 20
    ```

### 性能测试注意事项

1. 为测出最佳性能，需要关闭 Host CPU 变频。参考命令如下：

    ```shell
    echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
    cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
    ```
2. 如需运行权重较大的模型如`Llama2-70b/Qwen2-72b`，可以修改板卡配置，将芯片中分配给多媒体使用的一部分 DDR 内存分配给TPU. 修改方式如下：

    驱动安装成功后， 在`/lib/firmware/tpuv7/`目录下会有`sc11_config.ini`和`sc11_config_chip2.ini`两个文件，修改如下字段：

    ```shell
    share-mem-start=0x1e0000000
    share-mem-size=0x1e20000000
    ```
    重新加载驱动即可使配置生效。

## 准确率测试
纯文本准确度测试：目前支持在`MMLU`和`C-Eval`两个数据集上对TGI服务进行端到端准确率测试。
多模态准确度测试：目前支持在`MMMU`这个数据集上对TGI多模态服务进行端到端准确率测试。

如果使用该项目提供的准确性测试脚本，需要在host端安装一些python依赖包：

```shell
pip install -r evaluation/requirements.txt
```

### 准备测试数据集

MMLU数据集下载地址：
https://people.eecs.berkeley.edu/~hendrycks/data.tar

```shell
wget https://huggingface.co/datasets/ceval/ceval-exam/resolve/main/ceval-exam.zip
mkdir -p data/ceval
mv ceval-exam.zip data/ceval
cd data/ceval; unzip ceval-exam.zip
```

C-Eval数据集下载地址：
https://huggingface.co/datasets/ceval/ceval-exam/resolve/main/ceval-exam.zip

```shell
wget https://people.eecs.berkeley.edu/~hendrycks/data.tar
mkdir -p data/mmlu
mv data.tar data/mmlu
cd data/mmlu; tar xf data.tar
```

MMMU数据集下载地址：
https://huggingface.co/datasets/MMMU/MMMU

```shell
mkdir data
cd data
git clone https://huggingface.co/datasets/MMMU/MMMU
```

### 启动TGI服务

按照章节 [部署推理服务](#部署推理服务) 通过docker启动TGI推理服务，服务启动成功后可进行准确性测试。

### 准确率测试

按照前文描述以交互模式TGI docker。进入`evaluation`目录执行对应脚本可进行准确性测试，可以执行如下命令查看脚本参数：

```shell
python evaluation_xxx.py --help
```

以下是一些具体示例：

```shell
python eval/evaluate_mmlu.py -d data/mmlu/data/ -s results/mmlu/ --ip 127.0.0.1 --port 8080
python eval/evaluate_chat_mmlu.py -d data/mmlu/data/ -s results/mmlu_chat/ --ip 127.0.0.1 --port 8080
python eval/evaluate_ceval.py -d data/ceval/ -s results/ceval/ --ip 127.0.0.1 --port 8080
python eval/evaluate_chat_ceval.py -d data/ceval/ -s results/ceval_chat/ --ip 127.0.0.1 --port 8080
python eval/evaluate_mmmu.py -d data/MMMU --ip 127.0.0.1 --port 8080
```

Chat模式 VS Generation模式：

- Generation模式只会生成一个token，即答案选项。

- Chat模式会生成整个推理过程，包含答案选项。


## TPU Graph

推理时开启 TPU Graph 可以降低 Host 调度开销，在单 batch 情况或者 Host CPU 单核性能不高（如 RISC-V）时可以显著提升推理性能。

### 单测开启 TPU Graph

TPU Graph 捕获过程中要用到支持 Memory pool ID 的 PyTorch 内存分配器，单测时只要指定该内存分配器实现即可使用 TPU Graph 推理。

```shell
PYTORCH_TPU_ALLOCATOR=caching torchrun --nproc_per_node 8 --nnodes 1 server/tests/soph_test/test_model.py \
    --model-id /data/DeepSeek-V3/ --max-new-tokens 128 --input-length 128 --batch 1 --mode generate
```

### 服务启动

服务启动时还需额外配置 decode 过程中要捕获的 batch size。以启动一个最大8路请求，最大4k输入，最长8k上下文的服务为例，可参考如下命令启动服务。
各参数解释如下：
CHIP_MAP为c2c topo顺序，可用`tpu-smi --opmode=topology`查看连接成环的芯片顺序（非X处表示两个chip间连通），启动服务前请查看实际顺序，注意chip个数要与`--num-shard`一致。
TPU_GRAPHS为要捕获的batch size，TPU_GRAPHS的最大值请与`--max-batch-size`的值保持一致。
DEFAULT_GENERATION_LENGTH控制 output tokens 被切分的大小，服务用于性能测试时建议与max-new-tokens保持一致。
KVCACHE_BLOCKS为KVCACHE块的数量，当前请设置为 `--max-batch-total-tokens` 的1/16，并向上取整。
`--max-batch-size`为模型同时推理时最大可支持的batch数，请与TPU_GRAPHS的最大值保持一致。
`--max-input-tokens`为允许用户输入的最大长度，按token个数计算。
`--max-total-tokens`为用户的 输入+输出 的最大长度，按token个数计算。
`--max-batch-prefill-tokens`为prefill阶段最大支持的token数，性能测试时建议设为`--max-batch-size * --max-input-tokens`。
`--max-batch-total-tokens`为模型推理时潜在的总token数量，性能测试时建议设为`--max-batch-size * --max-total-tokens`。

```shell
docker run -v /data:/data -v /opt/:/opt/  \
    --env PYTORCH_TPU_ALLOCATOR=caching \
    --env TPU_GRAPHS=1,4,6,8 \
    --DEFAULT_GENERATION_LENGTH 4096 \
    --env CHIP_MAP=0,1,2,3,4,5,6,7 \
    --env KVCACHE_BLOCKS=4096 \
    -v /dev:/dev \
    --privileged -td \
    -p 8080:80 \
    --entrypoint /usr/src/server/soph_entrypoint.sh \
    --name tgi-deepseekv3-service soph_tgi:3.2.0-slim \
    --model-id /data/DeepSeek-V3 --num-shard 8 --max-batch-size 8 \
    --max-batch-prefill-tokens 32768 --max-batch-total-tokens 65536 \
    --max-input-tokens 4096 --max-total-tokens 8192

# 如手动启动请先添加环境变量
export CHIP_MAP=0,1,2,3,4,5,6,7
export DEFAULT_GENERATION_LENGTH=4096
export KVCACHE_BLOCKS=4096
PYTORCH_TPU_ALLOCATOR=caching TPU_GRAPHS=1,4,6,8 /usr/src/server/soph_entrypoint.sh \
    --model-id /data/DeepSeek-V3 --num-shard 8 --max-batch-size 8 --max-batch-prefill-tokens 32768 --max-batch-total-tokens 65536 --max-input-tokens 4096 --max-total-tokens 8192
```

### 注意

+ TPU Graph 暂时不兼容 prefill-chunking功能；
+ TPU Graph 比 eager mode 会占用更多内存，用做计算中间 buffer 和存储计算图。

## 框架特性及功能测试

### Prefix-Caching

#### 功能介绍

Prefix-Caching的核心思想是缓存系统提示和历史对话中的 KV Cache，以便在后续请求中复用，从而减少首次 Token 的计算开销。在长系统提示以及多轮对话的场景下，当一个新的请求到来的时候，通过前缀匹配查找新的请求是否命中缓存，如果命中了缓存，会复用KV Cache来完成这次请求。因此Prefix-Caching能够实现跨请求的 KV Cache 复用，从而显著提升 prefill 的性能，并降低新一轮请求的首次 Token 计算时间（Time To First Token，TTFT）。

#### 测试方法

1. 启动推理服务

首先进入docker并使用text-generation-launcher启动推理服务，打开Prefix-Caching功能，关闭指令缓存(排除指令缓存带来的性能收益)。以Qwen2-7B模型为例：

```shell
PREFIX_CACHING=1 DISABLE_CACHE=1 text-generation-launcher --model-id /data/Qwen2-7B-Instruct --hostname 127.0.0.1 -p 8020
```

2. 运行测试脚本

当服务成功Connected后，打开一个新的终端并进入同一个docker，运行测试脚本。

设计了4个测试问题，分别放在long_question_1.txt，long_question_2.txt，long_question_3.txt，long_question_4.txt文件中。这4个问题以同一篇文章作为背景，在文章末尾给出4个简短的问题。为了模拟长系统提示以及多轮对话的场景，运行脚本将4个测试问题按照顺序发送到推理服务中：

```shell
cd /workspace/text-generation-inference/evaluation/test_prefix_caching/
bash emulate_1_user_prefix.sh
```
其中，在测试脚本中首先发送了一个短问题long_question_0.txt，作用是排除第一次启动服务的其它耗时，因此不关注其推理时间。
4个测试问题均输出一个token来测试prefill 的性能，对比long_question_1.txt与之后命中缓存的问题long_question_2.txt，long_question_3.txt，long_question_4.txt的首token耗时，可以计算Prefix-Caching的收益。

### Prefill-Chunking

#### 功能介绍
当前推理框架中，Prefill阶段因密集计算表现为Compute-bound，而Decode阶段因频繁访存表现为Memory-bound，导致硬件资源利用不均衡。
针对这一问题，Prefill-Chunking（预填充分块）将Prefill请求的 prompts 切分为多个长短大致相同的 chunks，在这些 chunks 做Prefill的同一时刻捎带处理其他已就绪的 Decode 请求，也就是将处于 Prefill 阶段的请求与处于 Decode 阶段的请求组成一个批次（batch）进行计算，从而实现算力和带宽的利用率最大化。
此外，Prefill-Chunking功能也优化了用户体验。具体来说，传统实现中，TGI服务实例在同一时刻仅能处理单一阶段（Prefill优先），高并发时Decode易被阻塞，引发Token输出延迟。而Prefill-Chunking功能可以实现Decode Token连续输出，无需等待其他Prefill完成。

不过，当前架构暂不支持指令级并行，导致batch内的Decode和Prefill仍需顺序处理。这种做法虽然无法实现带宽和算力的利用率最大化，但能有效缓解Decode阻塞问题，提升用户体验。

#### 测试方法

1. 启动推理服务

首先进入docker并使用以下命令启动推理服务（以Qwen2-7B模型为例），开启Prefill-Chunking功能，并设置多个请求总共可以处理的最大的prefill token数量：

```shell
PREFILL_CHUNKING=1 text-generation-launcher --model-id /data/Qwen2-7B-Instruct --hostname 127.0.0.1 -p 8020 --max-batch-prefill-tokens 100
```

功能验证：若终端输出```Using prefill chunking = True```，表明功能已启用。

2. 运行测试脚本

服务启动后，在新终端中进入同一Docker容器，执行测试脚本：

```shell
cd /workspace/text-generation-inference/evaluation/test_prefill_chunking/
bash emulate_4_users_prefill_chunking.sh
```
这里设计了5个测试问题，每个问题的token数量约为600。
这里将max-batch-prefill-tokens参数设置为100实现对prefill做多次切块，该参数设置得越小，切块数量越多，每块的prefill token数量越少。
运行测试脚本，会同时将这5个问题发送到推理服务中，以模拟多轮对话场景。测试完成后，脚本所在目录将生成日志文件run_*_prefill.log。
通过检查日志中的输出结果可以验证功能的正确性：若输出内容通顺、连贯且合理，则证明prefill-chunking功能正常。

### 投机解码
#### 功能介绍
投机解码引入一个轻量草稿模型（Draft Model/Speculator），让其先行生成候选token，主模型（Target Model）则批量并行验证这些候选toke。核心流程如下：

  1. Propose：草稿模型在主模型推理结束后预测下一位置token。
  2. Score(Verify)：主模型并行验证这些token的正确性。
  3. Accept/Reject：如果草稿token被主模型验证通过，则直接采纳，否则主模型重新解码。

通过这一流程，在相同的输出token数目下，主模型的调用次数大幅减少，推理延迟显著下降。虽然单轮解码的计算量增加（增加了草稿模型推理时间及未接受token的验证计算量），但利用的是decode阶段闲置的算力资源，可以实现无损加速。
SOPHTPU现支持在TGI内进行DeepSeek-V3推理时，使用DeepSeek-V3的MTP层投机解码从而实现推理加速。

#### 测试方法

1. 单元测试：
参考[test_model.py单测脚本使用说明](#test_model.py单测脚本使用说明)， 测试时指定 `--speculate k` 参数即可开启投机解码功能, 其他参数按需指定。`k`值为需要草稿模型speculator提前生成的token数目。DeepSeek-V3 batch=128及以下实测， `k=2`能达到最大加速比。可同时开启TPU Graph进行额外加速。

  ```shell
  PYTORCH_TPU_ALLOCATOR=caching torchrun --nproc_per_node 8 --nnodes 1 tests/soph_test/test_model.py --model-id /data/DeepSeek-V3/ --mode=generate --input-length=128 --max-new-tokens=128 --speculate=2
  ```

2. 推理服务测试：
参考前文`text-generation-launcher`启动服务，开启投机解码功能，指定`--speculate k`参数即可。


## 开发者指南

本章节介绍在TGI框架进行调试相关的特性和工具。

### 常用环境变量介绍

| 环境变量名称          | 说明                                                    | 默认值            |
|----------------------|---------------------------------------------------------|-------------------|
| `DEVICE`             | 指定设备类型，`SOPHTPU`/`GPU`                            | `SOPHTPU`         |
| `DISABLE_CACHE`      | 是否禁用指令缓存。`1` 禁用，`0` 启用。                     | `1` |
| `DECODE_TOKEN_LEN`   | 解码时生成的最大 token 数量。                              | `10`              |
| `CONTEXT_LEN`        | 上下文长度，包括输入长度和解码长度。                      | `6`               |
| `KVCACHE_BLOCKS`     | 分配给KV 缓存的 block 数量。                             | -               |
| `DEBUG_MODE`         | 是否启用调试模式，`ON` 启用，`OFF` 关闭。                 | `OFF`             |
| `DEBUG_HIDDEN_LAYERS`| 调试模式下加载的模型层数。                                 | `3`               |
| `TENSOR_DUMP`        | 是否导出中间结果。                                         | `OFF`             |
| `ENABLE_PROFILE`     | 是否启用性能分析，`1` 启用，`0` 关闭。                      | `0`               |
| `TPUTRAIN_CORE_NUM`  | 使用的 TPU 核数量。                                        | `8`               |
| `CMODEL_FAST_EXEC`   | 是否使用 oneDNN 加速 cmodel。                              | `OFF`             |
| `OMP_NUM_THREADS`    | omp线程数量                                                 |cpu thread |
| `WORLD_SIZE`         | 总进程数，用于分布式训练。                                 | `1`               |
| `OMPI_COMM_WORLD_RANK`| OpenMPI 提供的 rank ID（优先级高于 `RANK`）。              | -                 |
| `OMPI_COMM_WORLD_SIZE`| OpenMPI 提供的总进程数（优先级高于 `WORLD_SIZE`）。        | -                 |
| `RANK`               | 当前进程的 rank ID，用于分布式推理/训练。              | `0`               |
| `CHIP_MAP`           | 芯片映射，用于指定使用的芯片 ID。                           | - |
| `PREFIX_CACHING`     | 是否开启前缀缓存功能，`1` 启用，`0` 关闭。                 | `0`               |
| `PREFILL_CHUNKING`   | 是否开启预填充分块功能，`1` 启用，`0` 关闭。                 | `0`               |

### 导出中间结果并查看

如果开启了TENSOR_DUMP，每个module的输入输出结果将以\
`<IDX>_<module.__class__.__name_>_input.pth`和\
`<IDX>_<module.__class__.__name_>_output.pth`文件命名形式保存在`/workspace/dumped_tensor/`中，\
可以通过`torch.load()`函数进行加载，其中`<IDX>`是每个module的唯一ID，与对应module的调用顺序相关。

### 启动性能分析

#### 全流程性能分析
1. 如需对模型推理全流程进行性能分析，`export ENABLE_PROFILE = 1`启用性能分析，单测脚本将会在warmup之后的推理过程进行性能分析。
2. 运行单测，当前工作目录下会生成性能分析中间结果`cdm_profile_data_dev<DEV_ID>-<IDX>`，\
其中`<DEV_ID>`是当前使用的设备ID，`<IDX>`是当前开启profile的ID。
3. 使用[profile工具](#profile工具)进行进一步可视化及分析。

#### 指定模块/算子性能分析
1. 如需对特定算子或推理模块进行性能分析，在需要分析的算子或模块前后添加代码：

    ```python
    torch.ops.my_ops.enable_profile(max_record_num, mode)
    # max_record_num = 1e6, mode = 0/1/2
    # ...... ## 待分析代码块_IDX
    torch.ops.my_ops.disable_profile()
    ```
2. 运行单测，如果在多个位置或代码块开启了profile记录, 可以根据调用顺序与生成目录`cdm_profile_data_dev<DEV_ID>-<IDX>`中的`<IDX>`对应。
3. 使用[profile工具](#profile工具)进行进一步可视化及分析。

### Profile工具

1. 工具简介：

    本工具用于分析模型推理过程中的性能瓶颈，包括算子执行时间、内存占用等。支持对全流程性能分析和指定模块/算子性能分析。

2. 发布地址：[bigTpuProfile · PyPI](https://pypi.org/project/bigTpuProfile/)

    使用详情见发布页。

      ```shell
      # 安装
      pip install bigTpuProfile
      # 使用 bigTpuProfile -h 查看可用参数
      bigTpuProfile cdm_profile_data_devX-X/ result_out --arch BM1690
      # 可视化结果存储于result_out
      ```

### GPU上运行TGI
如需在GPU上运行(社区版)TGI, 请使用TGI官方docker镜像:

```shell
docker pull ghcr.io/huggingface/text-generation-inference:latest
```
> 根据后续版本升级，请对应修改拉取镜像的版本号。

1. 快速开始（运行docker内置TGI框架）

    ```shell
    docker run --gpus all --privileged -itd --restart always \
      --name <CONTAINER_NAME> \
      -v $(pwd):/workspace \
      --shm-size 1g \
      -p 8080:80 \
      -v <MODEL_PATH>:/data \
      --entrypoint /bin/bash \
      ghcr.io/huggingface/text-generation-inference:latest
    ```

    上述TGI官方Docker镜像中已经安装好社区版版本TGI框架，如需修改源码进行调试或开发，需要重新编译对应TGI源码。

2. 运行源码编译安装的TGI框架

    ```shell
    cd /workspace
    realpath ./text-generation-inference/server > /usr/local/lib/python3.10/dist-packages/text_generation_server.pth
    cd text-generation-inference/server
    make gen-server
    ```
3. 按照前文步骤在TGI docker内启动推理服务。


## 批量测试说明

### 环境准备

1. 下载要测试的text-generation-inference镜像并创建容器，
2. 安装对应的驱动和runtime
3. 下载并检查权重
    1. 权重校验
      ```shell
      cd /usr/src/server
      python3 sophtools/check_sha256.py --model-id <MODEL_PATH>
      ```
    2. 删除重排权重缓存
 
      TGI版本升级后权重重排逻辑可能会发生变化，需删除重排权重的缓存
      ```shell
      rm -rf /data/.reorder_cache/
      ```
4. 执行测试脚本
