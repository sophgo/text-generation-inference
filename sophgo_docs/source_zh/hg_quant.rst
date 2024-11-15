Huggingface量化工具简介
==================================================

LLM推理和训练一样非常消耗资源。为解决这一问题,新想法层出不穷,大量项目已经开发出来提高推理的经济性。其中最重要的想法可以说是量化。

量化技术的重点是用较少的信息来表示数据，同时尽量不损失太多的准确性。这通常意味着转换数据到更低比特的数据类型上，以更少的比特来表示相同的信息。对于 LLM 模型来说，参数的数量是巨大的，并且是以 float32/float16/bf16 格式来训练的，但许多论文已经证明,4比特的数据宽度足以表示信息同时只带来以微不足道的精度损失,而其推理性能得到大幅提升。大多数量化方法只设计用于量化权重,计算将采用 BF16/F16 格式。

针对不同的使用情况,Huggingface社区开发了许多量化方法。因为每种方法都有自己的优缺点,您可以根据自己的使用情况运行这些集成方法中的任何一种,一个需要考虑的因素是与目标设备的兼容性,大多数方法都是针对GPU开发的,而对于在SOPHGO设备上部署,由于ASIC的特性,并非所有方法都适合。

以下是Huggingface 中量化方法的摘要：


.. figure:: ../assets/hg_quant_summary.png
   :align: center

   Huggingface量化工具列表

大多数方法是由Huggingface以外的个人或团队开发的,但已被Huggingface项目采用,它们都易于调用。我们将在接下来的章节中简要介绍这些方法,并在最后提出我们的建议。

AWQ
------------

AWQ是“Activation-aware Weight Quantization for LLM Compression and Acceleration”的缩写,论文发表在 https://arxiv.org/pdf/2306.00978,AWQ 的github项目发表在https://github.com/casper-hansen/AutoAWQ。
该方法基于这样一种理念:LLM 中并非所有权重都同等重要,只保护1%的突出权重可以大大减少量化误差,而突出权重通道是通过激活分布来识别的,激活分布可以通过离线统计来收集。

.. figure:: ../assets/hg_quant_awq.png
   :align: center

   AWQ量化方法

在实现过程中,矩阵乘算子权重的形状为(out_feature, in_feature),其中in_feature在SOPHGO mlir中通常用K表示,out_feature用N表示。在校准阶段,将寻找最佳量化系数,并在输入到量化模型的矩阵乘运算之前对激活进行量化,激活的量化过程很可能与其之前的Normal运算、矩阵乘权重相结合,它们被分组缩放,并找到最佳截断范围并进行截断,然后量化为低位(int4),并打包为 int32 数据类型。
在推理阶段，将权重解压缩，并通过与各组量化系数相乘将其恢复/反量化为浮点数据类型，然后以浮点格式计算推理结果。
使用AWQ对模块进行量化后,以前的矩阵乘运算将被带量化模块所取代,例如:Linear运算将被WQLinear_GEMM所取代,其中量化参数(权重、零点、量化系数)将被保存为Buffer。
从上面的描述来看,AWQ 的实现类似于Smoothing和分组量化,通常与GPTQ和其他算法一起使用。而且这种量化格式对ASIC实现非常友好。


.. code:: shell

   wget https://github.com/casper-hansen/AutoAWQ/releases/download/v0.1.8/autoawq-0.1.8+cu118-cp310-cp310-linux_x86_64.whl
	pip3 install --user autoawq-0.1.8+cu118-cp310-cp310-linux_x86_64.whl


.. code:: python

   from awq import AutoAWQForCausalLM
   from transformers import AutoTokenizer

   model_path = "facebook/opt-125m"
   quant_path = "opt-125m-awq"
   quant_config = {"zero_point": False, "q_group_size": 128, "w_bit": 4, "version":"GEMM"}

   # Load model
   model = AutoAWQForCausalLM.from_pretrained(model_path)
   tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

   # Quantize
   model.quantize(tokenizer, quant_config=quant_config)
   from transformers import AwqConfig, AutoConfig

   # modify the config file so that it is compatible with transformers integration
   quantization_config = AwqConfig(
      bits=quant_config["w_bit"],
      group_size=quant_config["q_group_size"],
      zero_point=quant_config["zero_point"],
      version=quant_config["version"].lower(),
   ).to_dict()

   # the pretrained transformers model is stored in the model attribute + we need to pass a dict
   model.model.config.quantization_config = quantization_config
   # a second solution would be to use Autoconfig and push to hub (what we do at llm-awq)


   # save model weights
   model.save_quantized(quant_path)
   tokenizer.save_pretrained(quant_path)

可以在opt-125m-awq目录中确认量化配置:

.. code:: shell

  "quantization_config": {
    "bits": 4,
    "group_size": 128,
    "modules_to_not_convert": null,
    "quant_method": "awq",
    "version": "gemm",
    "zero_point": false
  },

量化后的模型可以用以下命令加载和运行：

.. code:: python

   import awq
   from transformers import AutoTokenizer, AutoModelForCausalLM

   tokenizer = AutoTokenizer.from_pretrained("opt-125m-awq")
   model = AutoModelForCausalLM.from_pretrained("opt-125m-awq").to(0)

   text = "Hello my name is"
   inputs = tokenizer(text, return_tensors="pt").to(0)

   out = model.generate(**inputs, max_new_tokens=5)
   print(tokenizer.decode(out[0], skip_special_tokens=True))

ExLlama和ExLlama2是Llama的Python/C++/CUDA代码的GPU加速模块, 不适用于ASIC,关掉即可.


GPTQ
------------

GPTQ算法是一种训练后量化技术,基本思想是对权重矩阵的每一行进行独立量化，以找到误差最小的权重版本。
该算法的论文见 https://arxiv.org/pdf/2210.17323,代码项目见 https://github.com/AutoGPTQ/AutoGPTQ.git。
GPTQ是对最优脑量化(OBQ)的改进,它是经典的最优脑外科医生(OBS)二阶权重剪枝框架在量化方面的一种推广。OBQ按照量化误差的顺序逐一量化权重,并始终调整剩余权重。GPTQ进行了一系列重大修改,使其能够扩展到大型语言模型,与OBQ相比,计算速度提高了三个数量级。GPTQ量化过程如下图所示: 

#. 连续列块（粗体）在给定步骤中使用存储在 Cholesky 分解中的逆 Hessian 信息进行量化。
#. 剩余权重（蓝色）在步骤结束时进行更新。
#. 量化过程在每个区块内递归进行：中间的白色列目前正在进行量化。


.. figure:: ../assets/hg_quant_gptq.png
   :align: center

   GPTQ量化方法

量化后,权重沿输入特征(通常在 tpu-mlir 中表示为 K)打包并转置保存，零点打包不变但不转置。
除了量化配置中的位宽和对称设置外,还有另外两个选项:

    * damp_percent (“float”, *可选*, 默认为 0.1): 用于阻尼的平均黑森对角线的百分比。推荐值为 0.1。
    * desc_act (`bool`, *可选*，默认为`False`): 是否按激活大小递减的顺序量化列。将其设置为 “false ”可以显著加快推理速度，但困惑度可能会略微变差。也称为行为顺序。

desc_act 是根据输入通道的重要性量化权重的选项,可能有助于提高准确性。如果启用,元素的标度应按索引查找,而不是在组内广播,因此推理速度可能较慢,这对ASIC推理不友好,最好在ASIC推理中禁用该选项。
用GPTQ量化模型并保存后,可以像普通浮点模型一样加载并以更快的速度进行推理。

以下是量化模型的示例:


.. code:: python

   from transformers import AutoModelForCausalLM, AutoTokenizer, GPTQConfig

   model_id = "facebook/opt-125m"
   tokenizer = AutoTokenizer.from_pretrained(model_id)
   gptq_config = GPTQConfig(bits=4, dataset="wikitext2", tokenizer=tokenizer, use_exllama=False, desc_act=False)
   quantized_model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", quantization_config=gptq_config)

   quantized_model.save_pretrained("opt-125m-gptq")
   tokenizer.save_pretrained("opt-125m-gptq")

   # if quantized with device_map set
   #quantized_model.to("cpu")
   #quantized_model.save_pretrained("opt-125m-gptq")


HQQ
------------

半二阶量化(HQQ)通过快速鲁棒优化实现即时量化。它不需要校准数据,可用于量化任何模型。 HQQ专注于最小化权重误差,而非层激活误差。 只有矩阵乘算子会被量化,矩阵乘算子的偏置会保留为浮点类型,例如float16或bfloat16。
代码项目见 https://github.com/mobiusml/hqq.git。
HQQ支持不同的量化位宽,并提供不同的打包函数,主要的打包方法是:


#. 将权重重塑为 [-1, group_size] 
#. 将权重除以(32 或 8)/bitwith部分
#. 将各部分合并为 int32/int8

这种默认打包方式对ASIC推理不友好,需要更多步骤来拆包和重新打包。HQQ 的使用示例如下：


.. code:: python

   import torch
   import transformers
   from transformers import AutoModelForCausalLM, AutoTokenizer, HqqConfig

   quant_config  = HqqConfig(nbits=8, group_size=64)
   model_id = "facebook/opt-125m"
   tokenizer = AutoTokenizer.from_pretrained(model_id)

   model = transformers.AutoModelForCausalLM.from_pretrained(
      model_id,
      torch_dtype=torch.float16,
      device_map="cuda",
      quantization_config=quant_config
   )

   model_org = transformers.AutoModelForCausalLM.from_pretrained(
      model_id,
      torch_dtype=torch.float16,
      device_map="cuda",
   )

   question = "What is the capital of France?"
   context = "The capital of France is Paris."

   inputs = tokenizer.encode(context + question, return_tensors="pt")

   output = model.generate(inputs, max_length=150, num_return_sequences=1)
   output_org = model.generate(inputs, max_length=150, num_return_sequences=1)

   answer = tokenizer.decode(output[0], skip_special_tokens=True)
   answer_org = tokenizer.decode(output_org[0], skip_special_tokens=True)

   print(f"Generated Answer (HQQ): {answer}")
   print(f"Generated Answer (ORIG): {answer_org}")

本例中,原始模型和量化后模型都可以给出正确答案,说明量化精度很好。

.. code:: shell

   Generated Answer (HQQ): The capital of France is Paris.What is the capital of France?
   Paris, France.
   Generated Answer (ORIG): The capital of France is Paris.What is the capital of France?
   Paris, France.

量化后模型可以用以下代码加载和推理:

.. code:: python

   from hqq.models.hf.base import AutoHQQHFModel

   #Save: Make sure to save the model BEFORE any patching
   AutoHQQHFModel.save_quantized(model, quant_path)

   #Load
   model = AutoHQQHFModel.from_quantized(quant_path, device_map="cuda")
   output = model.generate(inputs.to("cuda"), max_length=150, num_return_sequences=1)
   answer = tokenizer.decode(output[0], skip_special_tokens=True)
   print(f"Generated Answer (LOADED): {answer}")

HQQ中可以对每个算子单独配置,并可以简单更改参数就可以使用多种后端进行加速,保存的量化后模型可以看到每个算子的量化配置:

.. code:: shell

   "decoder.fc1": {
      "offload_meta": false,
      "scale_quant_params": null,
      "weight_quant_params": {
        "axis": 0,
        "channel_wise": true,
        "group_size": 64,
        "nbits": 8,
        "optimize": true,
        "round_zero": false,
        "view_as_float": false
      },
      "zero_quant_params": {
        "channel_wise": false,
        "group_size": null,
        "nbits": 8,
        "optimize": false
      }
    },



EETQ
------------

EETQ库可以使用英伟达GPU的进行权重的int8 per-channel量化,从而使用来自FasterTransformer和TensorRT-LLM的高性能GEMM和GEMV内核。它将权重按通道量化为int8数据类型,在实现量化之前对权重进行转置,并根据不同架构的CUDA特性进行打包,因此对ASIC推理不友好。
代码项目见 https://github.com/NetEase-FuXi/EETQ。
以下是一个使用示例：


.. code:: python

   from transformers import AutoModelForCausalLM, EetqConfig
   model_path = "facebook/opt-125m"
   quantization_config = EetqConfig("int8")
   model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto", quantization_config=quantization_config)

   quant_path = "opt-125m-eetq"
   model.save_pretrained(quant_path)
   model = AutoModelForCausalLM.from_pretrained(quant_path, device_map="auto")


AQLM
------------

AQLM利用多个权重之间的相互依赖关系将它们量化在一起。AQLM将8-16个权重组表示为多个向量代码的总和。
该代码项目位于 https://github.com/Vahe1994/AQLM.git,它是 https://arxiv.org/pdf/2401.06118 的实现。
该论文主要有两个贡献：

#. 以输入自适应方式对权重矩阵进行量化。
#. 联合优化每transformer block的编码本参数。

编码的基本步骤如下:

#. 为第 i 个输出单元、第 j 组输入维度和第 m 个编码本优化单击编码，以最小化 MSE。
#. 找到最优编码本向量 C1, ..., CM,使与波束搜索相同的平方误差最小。
#. 执行 QAT,按block为单位最小化量化误差。

与GPTQ等较简单的量化方法相比,AQLM量化的校准时间要长得多,使用默认配置量化一个7B模型在单个A100 gpu上需要大约 1 天时间。同样，在单个 GPU上量化一个70B的模型需要10-14天。
通常情况下,每一层都有一本代码本。以下是 AQLM 的基本解包过程:


.. figure:: ../assets/hg_quant_aqlm.png
   :align: center

   AQLM量化方法


AQLM量化的反量化过程涉及查表,码本求和以及缩放回浮点数,对高性能ASIC推理不友好。
AQLM的示例也比较复杂,在git项目的main.py中进行了演示:


.. code:: shell

   python3 main.py "huggyllama/llama-7b" "wikitext2" \
   --nsamples=1024 \
   --val_size=128 \
   --num_codebooks=1 \
   --nbits_per_codebook=16 \
   --in_group_size=8 \
   --relative_mse_tolerance=0.01 \
   --finetune_batch_size=32 \
   --finetune_max_epochs=10 \
   --finetune_early_stop=3 \
   --finetune_keep_best \
   --local_batch_size=1 \
   --offload_activations \
   --wandb \
   --resume \
   --save "llama-7b-aqlm"


BnB
------------

Bits and Bytes 为LLM模型引入了8位和4位量化,8位量化将离群值保存为fp16,而将非离群值保存为int8,并将非离群值转换回fp16计算,最后将它们相加。这样可以降低离群值对模型性能的影响。4位量化可以进一步压缩模型,通常与QLoRA一起用于微调量化LLM。
8位量化是为了实现论文 https://arxiv.org/pdf/2208.07339 中的想法，该项目在 https://github.com/bitsandbytes-foundation/bitsandbytes。

#.	从输入的隐藏状态中，按列提取离群值（即大于某个阈值的值）。
#.	对 FP16 中的异常值和 int8 中的非异常值进行矩阵乘法运算。
#.	对非离群值结果进行去量化处理,并将离群值和非离群值结果相加,得到 FP16 中的完整结果。


.. figure:: ../assets/hg_quant_llmi8.png
   :align: center

   LLM.int8 Quantization Method

LLM.int8算法中涉及激活数据的筛选,对ASIC高速推理不友好。
以下是使用8bit量化的示例:


.. code:: python

   import torch
   from transformers import AutoModelForCausalLM, BitsAndBytesConfig

   bnb_config = BitsAndBytesConfig(
      load_in_8bit=True,
   )

   model_id = "facebook/opt-125m"
   model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb_config, device_map="auto")

   save_directory = "./opt-125m-bnb8"

   model.save_pretrained(save_directory)


量化结果可以在配置文件中查看:


.. code:: shell

   "quantization_config": {
      "_load_in_4bit": false,
      "_load_in_8bit": true,
      "bnb_4bit_compute_dtype": "float32",
      "bnb_4bit_quant_storage": "uint8",
      "bnb_4bit_quant_type": "fp4",
      "bnb_4bit_use_double_quant": false,
      "llm_int8_enable_fp32_cpu_offload": false,
      "llm_int8_has_fp16_weight": false,
      "llm_int8_skip_modules": null,
      "llm_int8_threshold": 6.0,
      "load_in_4bit": false,
      "load_in_8bit": true,
      "quant_method": "bitsandbytes"
   },

如果选择量化为4bit,权重会被量化为FP4或者NF4,当前ASIC实现中解码这些数据类型涉及查表,效率不高，所以并不友好。


Quanto
------------

Optimum Quanto 是用于optimum模块的pytorch量化后端。该项目位于 https://github.com/huggingface/optimum-quanto,它是一个通用的 pytorch 量化工具包,提供以下功能:

#. 权重量化(float8,int8,int4,int2) 
#. 激活量化(float8,int8)
#. 与模式无关(如 CV、LLM)
#. 设备无关(如 CUDA、MPS、CPU) 
#. 与 torch.compile 兼容 
#. 可轻松为特定设备添加自定义内核 
#. 支持量化感知训练

transformer模块中的quanto模块只能量化权重,如需更多量化选项,需要使用 quanto-lib。
对于激活量化,它是一种简单的 abs max 对称量化。模块用QmoduleMixin模块代替,输入用Qbytetensor代替,其中保存了量化后的数据类型和比例。
当权重被量化为int4/int2时,它们会被打包成块,在部署到ASIC进行推理之前,需要进行解包或排列。
Quanto正在成为一个复杂的量化后端,对ASIC推理不是很友好。
调用 Quanto 的示例如下：


.. code:: python

   from transformers import AutoModelForCausalLM
   from optimum.quanto import QuantizedModelForCausalLM, qint4

   model_path = "facebook/opt-125m"
   quant_path = "opt-125m-quanto"

   model = AutoModelForCausalLM.from_pretrained(model_path)
   print(model)
   qmodel = QuantizedModelForCausalLM.quantize(model, activations=qint4, weights=qint4) 
   print(qmodel)

   qmodel.save_pretrained(quant_path)

TorchAO
------------

PyTorch Architecture Optimization是一个可以自定义数据类型和优化的PyTorch库。它可以对权重、梯度、优化器和激活进行量化和稀疏化,以进行推理和训练。它可以可以兼容Huggingface上的大多数模型,并使用torch.compile和FSDP2。该工具使用torch的最新功能,例如bit打包功能等。
它支持PTQ量化、KV Cache量化、量化感知训练、FP8训练 和 稀疏化训练等功能并在训练中进行了其他优化。它提供了自动量化工具,通过比较每种量化技术对每层输入类型和形状的性能,自动确定对模型应用量化的最佳方式。

对于 PTQ量化,它支持:

* 只对权重进行量化：最适合内存受限的模型 
* 量化权值和激活度：最适用于计算绑定模型 
* 量化激活和权重并稀疏化权重 

以下是PTQ的示例:


.. code:: python

   # for torch 2.4+
   from torchao.quantization import quantize_, int4_weight_only
   group_size = 32

   import torch
   from transformers import AutoModelForCausalLM, AutoTokenizer

   model_path = "facebook/opt-125m"
   quant_path = "opt-125m-ao"

   # Load model
   model = AutoModelForCausalLM.from_pretrained('facebook/opt-125m', torch_dtype=torch.bfloat16, device_map="auto")
   #tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

   # you can enable [hqq](https://ithub.com/mobiusml/hqq/tree/master) quantization which is expected to improves accuracy through
   # use_hqq flag for `int4_weight_only` quantization
   use_hqq = False
   quantize_(model, int4_weight_only(group_size=group_size, use_hqq=use_hqq))
   qmodel=model.eval().cpu()
   #model.save_pretrained(quant_path)
   torch.save(qmodel.state_dict(), "opt-125m-ao/quantized_model_state_dict.pth")


总结
------------

随着 LLM 在工业领域的快速发展,对量化的要求越来越高,量化的方法也日新月异。但并不是所有的量化方法都是为ASIC设计的,SOPHON用户应选择其中最适合ASIC推理性能好的量化方法。

