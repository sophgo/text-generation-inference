# 在 TGI 开发环境中推理 Llama2

目前支持 Llama2 7B/70B 单芯/多芯推理

## Release 地址

ftp://172.28.141.89

其中包含项目代码、docker镜像和数据集

```shell
ftp 172.28.141.89
```


## 准备项目环境

### 项目代码

GitHub项目地址：https://github.com/sophgo/sophon-tgi （**GitHub代码仓暂不可用**，请移步 Gerrit 仓库 `	text-generation-inference`）

可以从Gerrit克隆最新代码，也可以从ftp上下载固定版本的发布代码

### 数据集

从ftp服务器上下载数据集后解压：

```shell
tar -xjvf llama-2-7b-chat-hf.tar.bz2 llama-2-7b-chat-hf
```

### Runtime环境

SOPHGO官网或者FTP服务器下载tpuv7_runtime安装包，并根据其中《TPUV7-RUNTIME快速入门指南.pdf》在host进行安装

### Docker环境

区别于ftp服务器上发布的 release docker镜像，在开发环境我们使用TGI官方docker镜像：

```shell
docker pull ghcr.io/huggingface/text-generation-inference:1.4
```

此镜像支持GPU推理，可以帮你验证SOPHON TPU和GPU推理结果的一致性

#### 创建 docker 容器

创建 docker 容器，将*`模型权重`*、*`text-generation-inference/server`*，*`text-generation-inference/proto`*文件夹映射进docker内，使我们的更改在docker内生效

```shell
docker run --privileged -itd --name <CONTAINER_NAME> --shm-size 1g -p 8080:80 -v <DATA_PATH>:/data -v text-generation-inference/server:/usr/src/server -v text-generation-inference/proto:/usr/src/proto --entrypoint 'bash' ghcr.io/huggingface/text-generation-inference:1.4
```


## 编译 & 安装

### 本地编译&安装 TGI 框架

上述TGI官方Docker镜像中已经安装好v1.4.3版本TGI框架，如果使用Sophon TPU进行推理则需要重新编译安装。

进入Docker容器：

```shell
docker exec -it <CONTAINER_NAME> bash
```

> 后续文档中如未特殊说明则表示在Docker容器中进行

源码模式编译并安装TGI框架

```shell
cd /usr/src/server && make install
```

本地源码方式编译安装可以让您的更改立即生效

### 安装torch-tpu

从ftp服务器上下载torch-tpu的包，解压并安装

```shell
tar -xzvf torch-tpu_<XXX>.tar.gz
pip install dist/torch_tpu-2.1.0.post1-cp310-cp310-linux_x86_64.whl
```

### 设置Sophon TPU环境

我们提供了脚本帮你一键设置 Sophon TPU 环境：

```shell
source /usr/src/server/soph_envsetup.sh
```

该脚本会帮助设置常用环境变量


### 常用环境变量介绍

| Name                | Description                                                | Default |
| ------------------- | ---------------------------------------------------------- | ------- |
| DEVICE              | 可选值SOPHTPU和GPU                                         | SOPHTPU |
| TPUTRAIN_CORE_NUM   | 使用的TPU核数量                                            | 8       |
| DEBUG_MODE          | debug模式，开启时DEBUG_HIDDEN_LAYERS生效                   | OFF     |
| DEBUG_HIDDEN_LAYERS | FlashLlamaModel中的block数量(7b总共32个block)              | 3       |
| TENSOR_DUMP         | 是否导出中间结果，结果会保存在/workspace/dumped_tensor目录 | OFF     |
| SKIP_H2D            | 是否跳过Host to Device(直接在device创建empty tensor)       | OFF     |
| KVCACHE_BLOCKS      | kvcache中block的数量(KVCACHE_BLOCKS*16即最大支持token数量) | 1024    |
| BACKBONE_CMD_FORBID | backbone只生成指令不执行cmodel                              | OFF     |
| TPUTRAIN_CORE_NUM   | 使用core数量                                                |        |
| CMODEL_FAST_EXEC    | 使用onednn加速cmodel                                        |  OFF   |
| OMP_NUM_THREADS     | omp线程数量                                                 |cpu thread |


### 导出中间结果并查看

如果开启了TENSOR_DUMP，每个module的输入输出结果将以`<IDX>_<module.__class__.__name_>_input.pth`和`<IDX>_<module.__class__.__name_>_output.pth`文件命名形式保存在`/workspace/dumped_tensor/`中，您可以通过`torch.load()`函数进行加载，其中`<IDX>`是每个module的唯一ID，跟module的调用顺序相关


## 测试

我们在`tests/soph_test`目录下提供了一些测试脚本，其中`test_whole_model.py`可以测试TGI框架中Llama2的全流程。

```shell
cd /usr/src/server && python3 tests/soph_test/test_whole_model.py
```

## 日志

tests/soph_test/test_whole_model.py 文件将打印一些中间层tensor相关信息，并保存在当前目录的`run_local_0.log`文件中。
如果采用text-generation-launcher启动全流程测试，则log保存在当前目录的`sophlog_0.log`文件中，同时可以设置环境变量LOG_LEVEL=DEBUG 以显示更为详尽的信息



## 70b 推理
> 建议设置 `OMP_NUM_THREADS=1`以防止线程过多时切换带来的开销

### 安装PPL
安装PPL及声明环境变量

```shell
pip install tpu-ppl -i https://pypi.tuna.tsinghua.edu.cn/simple