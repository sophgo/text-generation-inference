使用 SOPHON TPU 在 TGI 框架中推理 Llama2
========================================

本项目在\ `TGI
v1.4.3版本 <https://github.com/huggingface/text-generation-inference/releases/tag/v1.4.3>`__\ 上支持
Llama2 使用 Sophon TPU SG2260进行推理。

目前支持 Llama2 7B/70B 单芯/多芯推理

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

.. code:: shell

   docker build -t soph_tgi:0.1-slim -f Dockerfile_sophon_slim .

Runtime环境
~~~~~~~~~~~

SOPHGO官网或者FTP服务器下载tpuv7_runtime安装包，并根据其中《TPUV7-RUNTIME快速入门指南.pdf》在host进行安装

下面同样提供了免安装版本，参考 《启动 Llama2 推理服务》章节

启动 Llama2 推理服务
--------------------

docker 启动 Llama2 推理服务
~~~~~~~~~~~~~~~~~~~~~~~~~~~

docker 启动 Llama2
推理服务，将\ ``模型权重``\ 、\ ``运行时目录``\ 和\ ``device``\ 映射到docker容器中

Cmodel 推理
^^^^^^^^^^^

.. code:: shell

   docker run -td --restart always --name <CONTAINER_NAME> --shm-size 1g -p 8080:80 -v <DATA_PATH>:/data/llama-2-7b-chat-hf -v /opt/tpuv7:/opt/tpuv7 sophon_tgi:0.1-slim --model-id /data/llama-2-7b-chat-hf

说明： 1. Cmodel模式下不需要映射device，但需要映射runtime目录 2.
``TPUTRAIN_CORE_NUM=<CORE_NUM>`` 环境变量可以指定推理使用的TPU核数 3.
``CMODEL_FAST_EXEC=1`` 环境变量可以指定是否用oneDNN加速Cmodel推理

Device 推理
^^^^^^^^^^^

.. code:: shell

   docker run -td --restart always --name <CONTAINER_NAME> --shm-size 1g -p 8080:80 -v /dev/:/dev/ -v <DATA_PATH>:/data -v /opt/tpuv7:/opt/tpuv7 sophon_tgi:0.1 --model-id /data/llama-2-7b-chat-hf

说明： 1.
Device推理时需要将device和runtime目录映射到docker容器内。\ ``<X>``\ 表示device
ID，如果需要用到多个Device则需要将其全部映射到docker容器内 2.
``TPUTRAIN_CORE_NUM=<CORE_NUM>`` 环境变量可以指定推理使用的TPU核数

免安装runtime方式
^^^^^^^^^^^^^^^^^

解压runtime压缩包并映射到docker容器中

.. code:: shell

   docker run -td --restart always --name <CONTAINER_NAME> --shm-size 1g -p 8080:80 --device /etc/sg-sophon-drv-<X>:/etc/sg-sophon-drv-<X> -v <DATA_PATH>:/data -v $(realpath tpuv7-runtime-emulator-onednn_0.1.0_x86_64/opt/tpuv7/tpuv7-runtime-emulator-onednn_0.1.0/):/opt/tpuv7/tpuv7-current sophon_tgi:0.1 --model-id /data/llama-2-7b-chat-hf

docker容器创建后将自动启动TGI服务，在服务启动成功后可向服务器发送POST请求

发送推理请求
------------

生成模式
~~~~~~~

按如下格式向前文中映射的端口发送POST请求：

.. code:: shell

   curl 127.0.0.1:8080/generate -X POST -d '{"inputs":"What is Deep Learning?","parameters":{"max_new_tokens":20}}' -H 'Content-Type: application/json'

其中，你可以设置最大生成token数量 ``max_new_tokens``


Chat模式
~~~~~~~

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
