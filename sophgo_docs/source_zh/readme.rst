使用 SOPHON TPU 在 TGI 框架中 LLM 模型
======================================

本项目在\ `TGI
v2.2.0版本 <https://github.com/huggingface/text-generation-inference/releases/tag/v2.2.0>`__\ 上支持
Llama2 使用 Sophon TPU SG2260进行推理。

目前支持 Llama2 7B/70B，Qwen2
7B/72B，Llama3.1-8B，Llama3.1-70B，LLaVA模型推理

Release 地址
------------

ftp://172.28.141.89

其中包含项目代码、docker镜像和数据集

.. code:: shell

   ftp 172.28.141.89

准备项目环境
------------

数据集
~~~~~~

从ftp服务器上下载数据集后解压：

.. code:: shell

   tar -xjvf llama-2-7b-chat-hf.tar.bz2 llama-2-7b-chat-hf

Docker环境
~~~~~~~~~~

从 ftp 服务器下载docker镜像
^^^^^^^^^^^^^^^^^^^^^^^^^^^

从ftp服务器上下载docker镜像文件后加载该镜像文件：

.. code:: shell

   bunzip2 -c docker-soph_tgi-\<TAG\>.tar.bz2 | docker load

手动编译 docker 镜像
^^^^^^^^^^^^^^^^^^^^

如有需要可以手动编译docker镜像

.. code:: shell

   docker build -t soph_tgi:0.2-slim -f Dockerfile_sophon_slim .

Runtime环境
~~~~~~~~~~~

SOPHGO官网或者FTP服务器下载tpuv7_runtime安装包，并根据其中《TPUV7-RUNTIME快速入门指南.pdf》在host进行安装

部署模型推理服务
----------------

如果运行单测或者性能测试，请参考《单测/性能测试》

docker 启动模型推理服务
~~~~~~~~~~~~~~~~~~~~~~~

docker
启动模型推理服务，将\ ``模型权重``\ 、\ ``运行时目录``\ 和\ ``device``\ 映射到docker容器中

Cmodel 推理
^^^^^^^^^^^

.. code:: shell

   docker run -td --restart always --name <CONTAINER_NAME> --shm-size 1g -p 8080:80 -v <DATA_PATH>:/data/llama-2-7b-chat-hf -v /opt/tpuv7:/opt/tpuv7 soph_tgi:0.2-slim --model-id /data/llama-2-7b-chat-hf

说明： 1. Cmodel模式下不需要映射device，但需要映射runtime目录 3.
``CMODEL_FAST_EXEC=1`` 环境变量可以指定是否用oneDNN加速Cmodel推理

Device 推理
^^^^^^^^^^^

.. code:: shell

   docker run --privileged -td --restart always --name <CONTAINER_NAME> --shm-size 1g -p 8080:80 -v /dev/:/dev/  -v <DATA_PATH>:/data -v /opt/tpuv7:/opt/tpuv7 soph_tgi:0.2-slim --model-id /data/llama-2-7b-chat-hf --num-shard <SHARD_NUM>

说明： 1. Device推理时需要将device和runtime目录映射到docker容器内。 2.
c2c
topo默认顺序为\ ``0,1,2,3,4,5,6,7``\ ，若实际topo和默认topo不一致，需要在创建docker时添加CHIP_MAP环境变量，如-e
CHIP_MAP=x,x,x,x 3. ``SHARD_NUM``
表示使用并行推理的芯片数量，目前在llama2-7b上测试过单芯，在llama2-7b上测试过双芯

docker容器创建后将自动启动TGI服务，在服务启动成功后可向服务器发送POST请求

发送推理请求
------------

生成模式
~~~~~~~~

按如下格式向前文中映射的端口发送POST请求：

.. code:: shell

   curl 127.0.0.1:8080/generate -X POST -d '{"inputs":"What is Deep Learning?","parameters":{"max_new_tokens":20}}' -H 'Content-Type: application/json'

其中，可以设置最大生成token数量 ``max_new_tokens``

Chat模式
~~~~~~~~

按如下格式向前文中映射的端口发送POST请求：

.. code:: shell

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

日志
----

TGI服务启动成功后会在\ ``logs/sophlog_0.log``\ 文件中记录推理过程的日志信息,可通过如下形式查看:

.. code:: shell

   docker exec <CONTAINER_NAME> tail -f logs/sophlog_0.log

单测/性能测试
-------------

目前提供简单的python单测脚本测试模型推理性能，该模式需要交互模式进入docker容器后在容器内执行

单测脚本将会给出两次\ ``FTL``\ 和\ ``TPS``\ 性能数据，第一次为\ ``Warmup``\ ，第二次为真实推理性能

SC11板卡配置
~~~~~~~~~~~~

``BM1690``\ 芯片中有一部分给多媒体的DDR内存可以用于\ ``TPU``\ ，需要修改板卡配置才可以运行\ ``Llama2-70b/Qwen2-72b``\ 模型

驱动安装成功后在\ ``/lib/firmware/tpuv7/``\ 目录下会有\ ``sc11_config.ini``\ 和\ ``sc11_config_chip2.ini``\ 两个文件，修改如下字段：

.. code:: shell

   share-mem-start=0x1e0000000
   share-mem-size=0x1e20000000

修改完成后重启机器

启动docker容器
~~~~~~~~~~~~~~

.. code:: shell

   docker run --privileged -itd --name <CONTAINER_NAME> --shm-size 1g --entrypoint bash -v /dev/:/dev/ -v /opt/tpuv7/tpuv7-runtime_0.1.0/:/opt/tpuv7/tpuv7-current -v <DATA_PATH>:/data soph_tgi:0.2-slim

初始化环境
~~~~~~~~~~

.. code:: shell

   docker exec -it <CONTAINER_NAME> bash

.. code:: shell

   cd /usr/src/server

进入docker容器，进入\ ``/usr/src/server``\ 目录

.. code:: shell

   source soph_envsetup.sh

测试Llama2-7b/Qwen2-7b模型推理性能
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

测试Llama2-7b推理性能
^^^^^^^^^^^^^^^^^^^^^

.. code:: python

   CONTEXT_LEN=4096 DECODE_TOKEN_LEN=32 python3 tests/soph_test/test_whole_model.py --model llama --quantize gptq --batch 8

Qwen2-7b推理性能
^^^^^^^^^^^^^^^^

.. code:: python

   CONTEXT_LEN=4096 DECODE_TOKEN_LEN=32 python3 tests/soph_test/test_whole_model.py --model qwen --quantize gptq --batch 8

..

   可通过\ ``CONTEXT_LEN``\ 指定上下文长度，通过\ ``DECODE_TOKEN_LEN``\ 指定最大生成的token数量。

测试Llama2-70b/Qwen2-72b模型推理性能
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

测试Llama2-70b推理性能
^^^^^^^^^^^^^^^^^^^^^^

.. code:: python

   CONTEXT_LEN=1024 DECODE_TOKEN_LEN=32 torchrun --nproc_per_node 2 --nnodes 1 tests/soph_test/test_whole_parallel.py --model llama --batch 16

Qwen2-72b推理性能
^^^^^^^^^^^^^^^^^

.. code:: python

   CONTEXT_LEN=512 DECODE_TOKEN_LEN=32 torchrun --nproc_per_node 2 --nnodes 1 tests/soph_test/test_whole_parallel.py --model qwen --quantize gptq --batch 16

..

   可通过\ ``CONTEXT_LEN``\ 指定上下文长度，通过\ ``DECODE_TOKEN_LEN``\ 指定最大生成的token数量。

测试[LLaVa-Next (1.6)] 模型推理性能
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

测试输入准备
^^^^^^^^^^^^

1. 准备模型权重 下载模型权重并放置于docker内目录\ ``/data/``\ 下:
   `llava-v1.6-vicuna-7b <https://huggingface.co/liuhaotian/llava-v1.6-vicuna-7b>`__
2. 准备输入图片

通过单测脚本测试LLaVa-Next推理性能
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

1. 测试单芯性能：

   快速测试： ``python  python tests/soph_test/test_whole_llava.py``

   如需指定运行芯片，
   模型/输入路径，生成文本长度，测试batch数目等参数，可参考以下样例：

   .. code:: python

      CHIP_MAP=1 python tests/soph_test/test_whole_llava.py --model /data/llava-v1.6-vicuna-7b/  --image /data/images/chicken_on_money.png --max_new_tokens 20 --batch 8

2. 测试单卡双芯上推理性能
   ``python     CHIP_MAP=0,1 torchrun --nproc_per_node 2 --nnodes 1 test_whole_llava.py  --batch=4``

通过text-generation-launcher启动LLaVa-Next推理
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

1. 启动推理服务器 在TGI docker中启动推理服务器：
   ``shell     text-generation-launcher --model-id /data/llava-v1.6-vicuna-7b/  --hostname 0.0.0.0 -p 80``

2. 启动客户端

   在TGI docker的另一个终端或控制台中，启动客户端。

   此服务需要\ **text-generation**\ 库,
   可以通过pip安装：\ ``pip install text-generation``\ 。然后运行：

   .. code:: python

      cd /usr/src/server
      python tests/soph_test/test_client_llava.py --url  http://0.0.0.0:80/ --image /data/images/chicken_on_money.png --text 'What is shown in this image?' --max_new_tokens 20

准确率测试
----------

目前支持在\ ``MMLU``\ 和\ ``C-Eval``\ 两个数据集上对TGI服务进行端到端准确率测试。

如果使用该项目提供的准确性测试脚本，需要在host端安装一些python依赖包：

.. code:: shell

   pip install -r evaluation/requirements.txt

准备测试数据集
~~~~~~~~~~~~~~

MMLU数据集下载地址：
https://people.eecs.berkeley.edu/~hendrycks/data.tar

.. code:: shell

   wget https://huggingface.co/datasets/ceval/ceval-exam/resolve/main/ceval-exam.zip
   mkdir -p data/ceval
   mv ceval-exam.zip data/ceval
   cd data/ceval; unzip ceval-exam.zip

C-Eval数据集下载地址：
https://huggingface.co/datasets/ceval/ceval-exam/resolve/main/ceval-exam.zip

.. code:: shell

   wget https://people.eecs.berkeley.edu/~hendrycks/data.tar
   mkdir -p data/mmlu
   mv data.tar data/mmlu
   cd data/mmlu; tar xf data.tar

启动TGI服务
~~~~~~~~~~~

按照章节 `部署推理服务 <#部署推理服务>`__
通过docker启动TGI推理服务，服务启动成功后可进行准确性测试。

.. _准确率测试-1:

准确率测试
~~~~~~~~~~

进入\ ``evaluation``\ 目录执行对应脚本可进行准确性测试，可以执行如下命令查看脚本参数：

.. code:: shell

   python3 evaluation_xxx.py --help

以下是一些具体示例：

.. code:: shell

   python eval/evaluate_mmlu.py -d data/mmlu/data/ -s results/mmlu/ --ip 127.0.0.1 --port 8080
   python eval/evaluate_chat_mmlu.py -d data/mmlu/data/ -s results/mmlu_chat/ --ip 127.0.0.1 --port 8080
   python eval/evaluatet_ceval.py -d data/ceval/ -s results/ceval/ --ip 127.0.0.1 --port 8080
   python eval/evaluate_chat_ceval.py -d data/ceval/ -s results/ceval_chat/ --ip 127.0.0.1 --port 8080

Chat模式 VS Generation模式： -
Generation模式只会生成一个token，即答案选项。 -
Chat模式会生成整个推理过程，包含答案选项。

TGI模型支持列表
~~~~~~~~~~~~~~~

LLM model: \| model \| weight_type \| TP \| BATCH \| CONTEXT_LEN \|
DECODE_LEN \| TPS \| \|—————|————-|—-|——-|————-|————|——–\| \| Llama2-7B
\| fp16 \| 1 \| 16 \| 4096 \| 128 \| 98.3 \| \| Llama2-7B \| w4a16 \| 1
\| 16 \| 4096 \| 128 \| 113.2 \| \| Qwen2-7B \| w4a16 \| 4 \| 16 \| 4096
\| 128 \| 1361.3 \| \| Qwen2-72B \| w4a16 \| 8 \| 16 \| 4096 \| 128 \|
439.5 \| \| Llama3.1-8B \| w4a16 \| 8 \| 16 \| 4096 \| 128 \| 1235.7 \|
\| Llama3.1-70B \| fp16 \| 8 \| 8 \| 4096 \| 128 \| 138.8 \| \|
Llama3.1-70B \| w4a16 \| 8 \| 16 \| 65536 \| 128 \| 82.6 \|

多模态 model:

========== =========== == ===== =========== ========== =====
model      weight_type TP BATCH CONTEXT_LEN DECODE_LEN TPS
========== =========== == ===== =========== ========== =====
LLaVa-Next fp16        1  1     2974        20         25.9
LLaVa-Next fp16        1  8     2974        20         116.6
LLaVa-Next fp16        2  1     2974        20         37.8
LLaVa-Next fp16        2  8     2974        20         215.3
========== =========== == ===== =========== ========== =====

多模态模型中， CONTEXT_LEN 定义为图像特征转换为 token
序列后，与文本部分共同构成模型的输入上下文长度
