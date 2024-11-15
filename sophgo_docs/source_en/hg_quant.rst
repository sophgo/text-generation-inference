Introduction to Huggingface Quantization Tools
==================================================

LLM inference is resource consuming as well as training. Emergence of new ideas boom to solve the problem and a large number of projects have been developed to contribute to economical inference. Most important ideas among them would be quantization.

Quantization techniques focus on representing data with less information while also trying to not lose too much accuracy. This often means converting a data type to represent the same information with fewer bits, for LLM models, the amount of parameter is huge and trained in float32/float16/bf16 format, but it has been proved in many papers that 4bit data-width is enough to represent the information with trivial accuracy loss while achieving great performance increase. Most quantization methods are designed to quantize weight only, the calculation will be in F16 format.

The community has developed many quantization methods for various use cases. With Transformers, you can run any of these integrated methods depending on your use case because each method has their own pros and cons. Another parameter to consider is compatibility with target device, most of the methods are developed for GPU, for SOPHGO device, not all of them are suitable to implement due to the characteristic of the ASICs.

Following is the summary of quantization methods in Hugging face:


.. figure:: ../assets/hg_quant_summary.png
   :align: center

   Summary of Huggingface Quantization Tools

Most methods are developed by individual or team outside HuggingFace, but have been adopted in  HuggingFace project, and easy to invoke. We will give brief introduction to them in following chapters and reveal our recommendation at the end.


AWQ
------------

AWQ stands for “Activation-aware Weight Quantization for LLM Compression and Acceleration” the paper is at https://arxiv.org/pdf/2306.00978, github project of AWQ is at https://github.com/casper-hansen/AutoAWQ .
The method is based on the idea that not all weights in an LLM are equally important, protecting only 1% salient weights can greatly reduce quantization error,  and salient weight channels are identified by activation distribution, which can be collected by statistics offline. 


.. figure:: ../assets/hg_quant_awq.png
   :align: center

   AWQ Quantization Method

In implementation, the weight of Linear is in shape (out_feature, in_feature), where in_feature is often denoted by K in SOPHGO mlir, and out_feature denotes as N. Best scale will be searched in calibration phase, and the activation will be scaled before input to linear operation in quantized model, the scale process of activation is most probably combined to its preceding norm operation, to the weight of linear, they are scaled in groups, and find the best clip range and do clip and then quantized to lower bit (int4), and packed to int32 datatype.
In inference phase, the weight is unpacked and restored/dequanted to float datatype by multiply to the quantization scale in groups and the inference is calculated in float format. 
After the module is quantized with AWQ, former linear operations are replaced with quantized module, for example linear replaced by WQLinear_GEMM in which quantization parameters (weight,zero point, scales) are saved as buffer.
From above description, AWQ is implemented like smoothing and group quantization, it is often used together with GPTQ and other algorithms. And the quantized format is friendly to ASIC implementation.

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

and in  opt-125m-awq directory, the quant configuration can be checked:

.. code:: shell

  "quantization_config": {
    "bits": 4,
    "group_size": 128,
    "modules_to_not_convert": null,
    "quant_method": "awq",
    "version": "gemm",
    "zero_point": false
  },

And the quantized model can be loaded and run:

.. code:: python

   import awq
   from transformers import AutoTokenizer, AutoModelForCausalLM

   tokenizer = AutoTokenizer.from_pretrained("opt-125m-awq")
   model = AutoModelForCausalLM.from_pretrained("opt-125m-awq").to(0)

   text = "Hello my name is"
   inputs = tokenizer(text, return_tensors="pt").to(0)

   out = model.generate(**inputs, max_new_tokens=5)
   print(tokenizer.decode(out[0], skip_special_tokens=True))

ExLlama and ExLlama2 are Python/C++/CUDA implementations of the Llama model that are designed for faster inference with 4-bit GPTQ weights, for inference on ASIC, it is not necessary to enable, so change the default enabled feature off is enough.


GPTQ
------------

GPTQ algorithm is a post-training quantization technique where each row of the weight matrix is quantized independently to find a version of the weights that minimizes the error. 
The paper of this algorithm is at https://arxiv.org/pdf/2210.17323, and code prject is at https://github.com/AutoGPTQ/AutoGPTQ.git
The idea of GPTQ is improvement to  Optimal Brain Quantization (OBQ), which is a kind of generalization of the classic Optimal Brain Surgeon (OBS) second-order weight pruning frame  in quantization. OBQ quantizes weights one-by-one, in order of quantization error, always adjusting the remaining weights.  GPTQ perform a series of major modifications, which allow it to scale to large language models, providing more than three orders of magnitude computational speedup comparing to OBQ.  GPTQ quantization procedure is illustrated in following graph, 

#. Blocks of consecutive columns (bolded) are quantized at a given step, using the inverse Hessian informa-tion stored in the Cholesky decomposition.
#. And the remaining weights (blue) are updated at the end of the step.
#. The quantization procedure is applied recursively inside each block: the white middle column is currently being quantized.


.. figure:: ../assets/hg_quant_gptq.png
   :align: center

   GPTQ Quantization Method

After quantized, the weight is packed along the input_feature (often denote as K in tpu-mlir) and saved transposed, zero points pack the same but not transposed.
Besides the bit width and symmetric setting in quantization configuration, there are two other options:

   * damp_percent (`float`, *optional*, defaults to 0.1): The percent of the average Hessian diagonal to use for dampening. Recommended value is 0.1.
   * desc_act (`bool`, *optional*, defaults to `False`): Whether to quantize columns in order of decreasing activation size. Setting it to False can significantly speed up inference but the perplexity may become slightly worse. Also known as act-order.

desc_act is the option to quant weight according to the importance of input channels and may be helpful to accuracy. If enabled, the scale of an element should be looked up by index rather than be broadcast within the group,  so the inference speed may be slower, it is not friendly to ASIC inference, it is better to disable this option in ASIC inference.
After quantized the model with GPTQ and save it, it can be loaded as normal float models and inference in faster speed.

Following is an example to quantize the model:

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

Half-Quadratic Quantization (HQQ) implements on-the-fly quantization via fast robust optimization. It doesn’t require calibration data and can be used to quantize any model.  HQQ focuses specifically on minimizing errors in the weights rather than the layer activation.  Only linear will be quantized, and bias in linear is kept in compute datatype, eg. float16 or bfloat16.
The code project is at https://github.com/mobiusml/hqq.git
HQQ support different quant bit width, and provide different pack functions, main method of packing is:

#. reshape weight to [-1, group_size]
#. divide weight to (32 or 8) / bitwith parts
#. combine the parts to int32/int8

this default packing is not friendly to ASIC inference, and need more steps to unpack and repack.
Example usage of HQQ as following:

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

In this example, the quantized model and original model both give the correct answer, showing the accuracy of quantized model is good.

.. code:: shell

   Generated Answer (HQQ): The capital of France is Paris.What is the capital of France?
   Paris, France.
   Generated Answer (ORIG): The capital of France is Paris.What is the capital of France?
   Paris, France.

quantized model can be save and load as:

.. code:: python

   from hqq.models.hf.base import AutoHQQHFModel

   #Save: Make sure to save the model BEFORE any patching
   AutoHQQHFModel.save_quantized(model, quant_path)

   #Load
   model = AutoHQQHFModel.from_quantized(quant_path, device_map="cuda")
   output = model.generate(inputs.to("cuda"), max_length=150, num_return_sequences=1)
   answer = tokenizer.decode(output[0], skip_special_tokens=True)
   print(f"Generated Answer (LOADED): {answer}")

It is possible to configure quantize parameter for every operation in HQQ. More backend can be set for HQQ inference to speedup, with minus different requirements on quantization parameter. And in the saved model configuration, quantize parameter for each op can be found:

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

The EETQ library supports int8 per-channel weight-only quantization for NVIDIA GPUS. The high-performance GEMM and GEMV kernels are from FasterTransformer and TensorRT-LLM. It quantize the weight by channel into int8 datatype, the weight is transposed before implement quantization, and packed according to CUDA features of different arch, it is not friendly to ASIC inference.
The code project is at https://github.com/NetEase-FuXi/EETQ
Following is an example to use it:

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

Additive Quantization of Language Models (AQLM) is a Large Language Models compression method. It quantizes multiple weights together and takes advantage of interdependencies between them. AQLM represents groups of 8-16 weights as a sum of multiple vector codes.
The code project is at https://github.com/Vahe1994/AQLM.git, and it is the implementation of https://arxiv.org/pdf/2401.06118, Extreme Compression of Large Language Models via Additive Quantization
There are mainly two contributions proposed in the paper:

#. learned additive quantization of weight matrices in input-adaptive fashion.
#. joint optimization of codebook pa-rameters across each transformer blocks.

And the basic procedure of encoding is:

#. Fine the one-hot code for the i-th output unit, j-th group of input dimensions and m-th codebook to minimize MSE.
#. Find the optimal codebook vec-tors C1, ..., CM that minimize the same squared error as the beam search.
#. Perform QAT to minimize quantization errors by blocks.

AQLM quantization takes considerably longer to calibrate than simpler quantization methods such as GPTQ, quantizing a 7B model with default configuration takes about 1 day on a single A100 gpu. Similarly, quantizing a 70B model on a single GPU would take 10-14 days. 
Usually the there will be one code book for every layer, and the following is the basic unpack process of AQLM:


.. figure:: ../assets/hg_quant_aqlm.png
   :align: center

   AQLM Quantization Method


The de-quantize process in ASIC involves table look up and sum of codes and scale back to float, it is not friendly to high performance.
Example of AQLM is more complicated too, it is demonstrated in main.py of the git project:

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

Bits and Bytes introduces 8 bit and 4 bit quantization for LLM models, 8-bit quantization multiplies outliers in fp16 while non-outliers in int8, and converts the non-outlier values back to fp16, and then adds them together to return the weights in fp16. This reduces the degradative effect outlier values have on a model’s performance. 4-bit quantization compresses a model even further, and it is commonly used with QLoRA to finetune quantized LLMs.
8 bit quantization is to implement the idea in the paper https://arxiv.org/pdf/2208.07339, and the project is at https://github.com/bitsandbytes-foundation/bitsandbytes. The idea is to save selected outlier weights in float format, and the other weights in int8, and add the separated matrix multiply result.

#.	From the input hidden states, extract the outliers (i.e. values that are larger than a certain threshold) by column. 
#.	Perform the matrix multiplication of the outliers in FP16 and the non-outliers in int8. 
#.	Dequantize the non-outlier results and add both outlier and non-outlier results together to receive the full result in FP16. 

.. figure:: ../assets/hg_quant_llmi8.png
   :align: center

   LLM.int8 Quantization Method

The algorithm involves selection of data in activation, it is not friendly to ASIC inference. 
Following is the example to use 8 bit quantization:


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

Quantization result can be checked in configuration files:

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

By selecting to quantize to 4 bit, the weights are quantized to FP4 or NF4, in current ASIC, the data type should be converted back to float 16 via table lookup, and is not friendly to high performance.

Quanto
------------

Optimum Quanto is a pytorch quantization backend for optimum, the project is at https://github.com/huggingface/optimum-quanto, it is a versatile pytorch quantization toolkit that provides:

#.	weights quantization (float8,int8,int4,int2) 
#.	activation quantization (float8,int8) 
#.	modality agnostic (e.g CV,LLM) 
#.	device agnostic (e.g CUDA,MPS,CPU) 
#.	compatibility with torch.compile 
#.	easy to add custom kernel for specific device 
#.	supports quantization aware training

The quanto module in transformers can quantize weight only, for more options of quantization, quanto-lib is recommended.
For activation quantization, it is a simple abs max symmetric quantization.  Modules are replaced with QmoduleMixin module, and input is replaced with Qbytetensor in which the quantized datatype and scale are saved.
When weight is quantized to int4/int2, they are packed in blocks, there should be unpack or arrangement before send to ASIC for inference. 
Quanto is in the process of being a complicated quantize back end, and am not very friendly to ASIC inference yet.
Example of calling Quanto is as following:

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

PyTorch Architecture Optimization is a PyTorch library for custom data types & optimizations. Quantize and sparsify weights, gradients, optimizers & activations for inference and training, it works with torch.compile() and FSDP2 over most PyTorch models on Huggingface out of the box. The tool uses latest feature in torch, e.g. bit packing.
It has function in PTQ, KV Cache Quantization, Quantization Aware Training  and FP8 training and sparse training and other optimization in training. It provides autoquantization tool to automatically determine the best way to apply quantization to your model by comparing the performance of each quantization technique to each layer for the input types and shapes you care about.

For PTQ, it supports:

*	Quantize only the weights: works best for memory bound models 
*	Quantize the weights and activations: works best for compute bound models 
*	Quantize the activations and weights and sparsify the weight 

Following is example to PTQ:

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


Summary
------------

With the fast developping of LLM in industy, the requirement to quantization is increasing, and the methods of quantization are changing rapidly, too. But not all of them are designed for ASIC, SOPHON users should choose the kinds perform well in inference.
