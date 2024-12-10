使用 SOPHON TPU 在 TGI 框架中 LLM 模型
======================================

本项目在\ `TGI
v2.2.0版本 <https://github.com/huggingface/text-generation-inference/releases/tag/v2.2.0>`__\ 上支持
Llama2 使用 Sophon TPU SG2260进行推理。

目前支持 Llama2 7B/70B，Qwen2 7B/72B 单芯/双芯推理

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

下面同样提供了免安装版本，参考 《启动 Llama2 推理服务》章节

部署 Llama2 推理服务
--------------------

如果运行单测或者性能测试，请参考《单测/性能测试》

docker 启动 Llama2 推理服务
~~~~~~~~~~~~~~~~~~~~~~~~~~~

docker 启动 Llama2
推理服务，将\ ``模型权重``\ 、\ ``运行时目录``\ 和\ ``device``\ 映射到docker容器中

Cmodel 推理
^^^^^^^^^^^

.. code:: shell

   docker run -td --restart always --name <CONTAINER_NAME> --shm-size 1g -p 8080:80 -v <DATA_PATH>:/data/llama-2-7b-chat-hf -v /opt/tpuv7:/opt/tpuv7 sophon_tgi:0.2-slim --model-id /data/llama-2-7b-chat-hf

说明： 1. Cmodel模式下不需要映射device，但需要映射runtime目录 3.
``CMODEL_FAST_EXEC=1`` 环境变量可以指定是否用oneDNN加速Cmodel推理

Device 推理
^^^^^^^^^^^

.. code:: shell

   docker run --privileged -td --restart always --name <CONTAINER_NAME> --shm-size 1g -p 8080:80 -v /dev/:/dev/  -v <DATA_PATH>:/data -v /opt/tpuv7:/opt/tpuv7 sophon_tgi:0.2-slim --model-id /data/llama-2-7b-chat-hf --num-shard <SHARD_NUM>

说明： 1. Device推理时需要将device和runtime目录映射到docker容器内。 3.
``SHARD_NUM``
表示使用并行推理的芯片数量，目前在llama2-7b上测试过单芯，在llama2-7b上测试过双芯

docker容器创建后将自动启动TGI服务，在服务启动成功后可向服务器发送POST请求

发送推理请求
------------

生成模式
~~~~~~~~

按如下格式向前文中映射的端口发送POST请求：

.. code:: shell

   curl 127.0.0.1:8080/generate -X POST -d '{"inputs":"What is Deep Learning?","parameters":{"max_new_tokens":20}}' -H 'Content-Type: application/json'

其中，你可以设置最大生成token数量 ``max_new_tokens``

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

项目代码发布地址
----------------

GitHub项目地址：https://github.com/sophgo/sophon-tgi
（\ **GitHub代码仓暂不可用**\ ，请移步 Gerrit 仓库
``text-generation-inference``\ ）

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

测试\ `LLaVa-Next (1.6) <https://huggingface.co/llava-hf/llava-v1.6-vicuna-7b-hf>`__ 模型推理性能
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

通过单测脚本测试LLaVa-Next推理性能
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code:: python

   DECODE_TOKEN_LEN=20 python3 tests/soph_test/test_whole_llava.py --model /data/llava-v1.6-vicuna-7b/  --image tests/soph_test/images/chicken_on_money.png

通过text-generation-launcher启动LLaVa-Next推理
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

1. Launch Server

   Initiate the inference server in TGI docker:

.. code:: shell

   text-generation-launcher --model-id /data/llava-v1.6-vicuna-7b/  --hostname 0.0.0.0 -p 80

2. Launch Client

   From a separate terminal or console in TGI docker, launch the client.

   **text-generation** library is required for this service. Otherwise
   you can install it using pip: ``pip install text-generation``. Then
   running:

.. code:: python

   test_client_llava.py [--url URL] [--image IMAGE] [--text TEXT] [--max_new_tokens MAX_NEW_TOKENS]
