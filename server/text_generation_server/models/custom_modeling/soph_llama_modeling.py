# coding=utf-8

from contextlib import contextmanager
from typing import List, Optional, Tuple

import torch
import torch.distributed

from torch import nn
import torch.nn.functional as F
from transformers.activations import ACT2FN

from text_generation_server.utils.import_utils import SYSTEM

from text_generation_server.layers import (
    TensorParallelRowLinear,
    TensorParallelColumnLinear,
    TensorParallelEmbedding,
    SpeculativeHead,
    TensorParallelMultiAdapterLinear,
    TensorParallelAdapterRowLinear,
)
from text_generation_server.layers.rotary import PositionRotaryEmbedding
from text_generation_server.layers.layernorm import (
    FastRMSNorm,
)
from text_generation_server.utils.weights import (
    UnquantizedWeight,
    Weights,
)
from text_generation_server.layers.fp8 import HybridFP8UnquantLoader

from text_generation_server.layers.linear import (
    get_linear
)

from text_generation_server.layers.attention.common import (
    Seqlen
)

from text_generation_server.layers.gptq import (
    GPTQWeightsLoader, GPTQWeight
)

from typing import Optional, List, Tuple
import os
import time
import soph_config
import torch_tpu
from loguru import logger
# import ppl
# import ppl.language as pl


@contextmanager
def no_fp8(weights: Weights):
    """De-activate fp8 auto conversion for the duration of this context manager"""
    weights_loader = weights.weights_loader
    if isinstance(weights_loader, HybridFP8UnquantLoader) and weights_loader.to_fp8:
        weights_loader = HybridFP8UnquantLoader(
            weights_loader.activation_scale_ub, to_fp8=False
        )

    with weights.use_loader(weights_loader):
        yield

# def _load_gqa(config, prefix: str, weights):
#         assert config.hidden_size % config.num_attention_heads == 0
#         assert config.num_attention_heads % weights.process_group.size() == 0

#         weight = weights.get_multi_weights_col(
#             prefixes=[f"{prefix}.q_proj", f"{prefix}.k_proj", f"{prefix}.v_proj"],
#             quantize=config.quantize,
#             dim=0,
#         )

#         if config.quantize not in ["gptq", "awq"]:
#             weight = weight.to(dtype=weights.dtype).to(device=weights.device)

#             head_size = config.hidden_size // config.num_attention_heads
#             num_heads = config.num_attention_heads // weights.process_group.size()
#             num_key_value_heads = config.num_key_value_heads // weights.process_group.size()
#             assert list(weight.shape) == [
#                 (num_heads + 2 * num_key_value_heads) * head_size,
#                 config.hidden_size,
#             ], f"{list(weight.shape)} != {[(num_heads + 2 * config.num_key_value_heads) * head_size, config.hidden_size]}"

#         return TensorParallelColumnLinear(
#             get_linear(weight, bias=None)
#         )

# def _load_attention(config, prefix, weights, is_prefill):
#     if config.num_attention_heads != config.num_key_value_heads:
#         return _load_gqa(config, prefix, weights)
#     else:
#         if config.model_type == "baichuan":
#             return TensorParallelColumnLinear.load_qkv(
#                 config,
#                 prefix=f"{prefix}.W_pack",
#                 weights=weights,
#                 bias=False,
#             )
#         else:
#             if config.quantize == 'gptq':
#                 if is_prefill:
#                     # TODO: correct the prefixes name for dequant weights
#                     prefixes=[f"{prefix}.q_proj", f"{prefix}.k_proj", f"{prefix}.v_proj"]
#                     weight = weights.get_multi_weights_col(
#                         prefixes, dim=0
#                     )
#                     return FastLinear(weight=weight, bias=None)
#                 else:
#                     prefixes=[f"{prefix}.q_proj", f"{prefix}.k_proj", f"{prefix}.v_proj"]
#                     weight = weights.get_multi_weights_col(
#                         prefixes, dim=0
#                     )
#                     qweight, qzeros, scales, g_idx, bits, groupsize, _ = weight
#                     return QuantLinear(
#                         qweight,
#                         qzeros,
#                         scales,
#                         g_idx,
#                         None,
#                         bits,
#                         groupsize,
#                     )
#             else:
#                 prefixes=[f"{prefix}.q_proj", f"{prefix}.k_proj", f"{prefix}.v_proj"]
#                 weight = weights.get_multi_weights_col(
#                     prefixes, dim=0
#                 )
#                 return FastLinear(weight=weight, bias=None)

def load_attention(config, prefix: str, weights, layer_id):
    # Only defined in granite.
    bias = getattr(config, "attention_bias", False)
    head_size = config.hidden_size // config.num_attention_heads
    sizes = None
    prefixes = None

    if config.model_type == "phi3":
        prefix = f"{prefix}.qkv_proj"
        base_layer = TensorParallelColumnLinear.load_qkv(
            config,
            prefix=prefix,
            weights=weights,
            bias=bias,
            num_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
        )
    elif config.model_type == "baichuan":
        prefix = f"{prefix}.W_pack"
        base_layer = TensorParallelColumnLinear.load_qkv(
            config,
            prefix=prefix,
            weights=weights,
            bias=bias,
            num_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
        )
    else:
        prefixes = ["q_proj", "k_proj", "v_proj"]
        sizes = [
            head_size * config.num_attention_heads,
            head_size * config.num_key_value_heads,
            head_size * config.num_key_value_heads,
        ]

        if isinstance(weights.weights_loader, GPTQWeightsLoader):
            qweight = torch.cat(
                [weights.get_sharded(f"{prefix}.{p}.qweight", dim=0, to_dtype=False) for p in prefixes], dim=0
            )
            scales = torch.cat(
                [weights.get_sharded(f"{prefix}.{p}.scales", dim=0, to_dtype=False) for p in prefixes], dim=0
            )
            qzeros = torch.cat(
                [weights.get_sharded(f"{prefix}.{p}.qzeros", dim=0, to_dtype=False) for p in prefixes], dim=0
            )
            scales = torch.cat((scales, qzeros), axis=-1).contiguous()

            weight = GPTQWeight(
                qweight=qweight,
                qzeros=None,
                scales=scales,
                g_idx=None,
                bits=weights.weights_loader.bits,
                groupsize=weights.weights_loader.groupsize,
                use_awq_kernel=weights.weights_loader.quantize == "awq",
                use_exllama=False,
            )
            if bias:
                b = [weights.get_sharded(f"{p}.bias", dim=0) for p in prefixes]
                bias = torch.cat(b, dim=0)
            else:
                bias = None
            base_layer = TensorParallelColumnLinear(get_linear(weight, bias))
        else:
            base_layer = TensorParallelColumnLinear.load_multi(
                config,
                prefixes=[f"{prefix}.q_proj", f"{prefix}.k_proj", f"{prefix}.v_proj"],
                dim=0,
                weights=weights,
                bias=bias,
            )

    return TensorParallelMultiAdapterLinear.load(
        base_layer=base_layer,
        layer_id=layer_id,
        layer_names=prefixes,
        sizes=sizes,
        process_group=weights.process_group,
    )


def load_oproj(config, prefix: str, weights, layer_id):
    if isinstance(weights.weights_loader, GPTQWeightsLoader):
        bias = getattr(config, "attention_bias", False)
        qweight = weights.get_sharded(f"{prefix}.o_proj.qweight", dim=1, to_dtype=False)
        scales = weights.get_sharded(f"{prefix}.o_proj.scales", dim=1, to_dtype=False)
        qzeros = weights.get_sharded(f"{prefix}.o_proj.qzeros", dim=1, to_dtype=False)
        scales = torch.cat((scales, qzeros), axis=-1).contiguous()

        if bias and weights.process_group.rank() == 0:
            bias = weights.get_tensor(f"{prefix}.bias", to_dtype=False)
        else:
            bias = None
        weight = GPTQWeight(
            qweight=qweight,
            qzeros=None,
            scales=scales,
            g_idx=None,
            bits=weights.weights_loader.bits,
            groupsize=weights.weights_loader.groupsize,
            use_awq_kernel=weights.weights_loader.quantize == "awq",
            use_exllama=False,
        )
        return TensorParallelRowLinear(
            get_linear(weight, bias),
            process_group=weights.process_group,
        )
    return TensorParallelRowLinear.load(
        config,
        prefix=f"{prefix}.o_proj",
        weights=weights,
        bias=False,
    )
class SophLlamaRMSNorm(nn.Module):
    def __init__(self, prefix, weights, eps=1e-6):
        super().__init__()
        weight = weights.get_tensor(f"{prefix}.weight")
        self.weight = nn.Parameter(weight)
        self.variance_epsilon = eps

    def forward(self, output, hidden_states, residual=None):
        if residual is not None:
            hidden_states += residual
        residual = hidden_states
        torch.ops.my_ops.rmsnorm_forward(
            hidden_states,
            self.weight,
            None,
            output,
            hidden_states.dim() - 1,
            self.variance_epsilon,
        )
        return residual

class FlashLlamaAttention(torch.nn.Module):
    def __init__(
        self,
        index: int,
        prefix: str,
        config,
        weights,
    ):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.hidden_size = config.hidden_size
        self.head_size = self.hidden_size // self.num_heads

        # Setting defaults for baichuan custom config which doesn't apply them.
        config.rope_theta = getattr(config, "rope_theta", 10000)
        config.num_key_value_heads = getattr(
            config, "num_key_value_heads", config.num_attention_heads
        )

        self.softmax_scale = self.head_size**-0.5

        if self.num_heads % weights.process_group.size() != 0:
            raise ValueError(
                f"`num_heads` must be divisible by `num_shards` (got `num_heads`: {self.num_heads} "
                f"and `num_shards`: {weights.process_group.size()}"
            )
        self.num_heads = self.num_heads // weights.process_group.size()
        self.num_key_value_heads = (config.num_key_value_heads // weights.process_group.size())

        self.query_key_value = load_attention(config, prefix, weights, index)
        self.o_proj = load_oproj(config, prefix, weights, index)

        self.quantized = config.quantize

    def forward(
        self,
        hidden_states,
        cos,
        sin,
        cu_seqlen_prefill,
        kv_cache,
        block_tables,
        slots,
        input_lengths,
        cache_lengths,
        max_s,
        adapter_data,
        mask,
        attn_output
    ):
        if self.quantized:
            qkv = self.query_key_value(hidden_states, adapter_data, output=attn_output[0])
        else:
            qkv = self.query_key_value(hidden_states, adapter_data, output=attn_output[0])
        query, key, value = qkv.split(
            [
                self.head_size * self.num_heads,
                self.head_size * self.num_key_value_heads,
                self.head_size * self.num_key_value_heads,
            ],
            dim=1,
        )
        query = query.view(-1, self.num_heads, self.head_size)
        kv_view = lambda x : x.view(-1, self.num_key_value_heads, self.head_size)
        key = kv_view(key)
        value = kv_view(value)

        block_size = kv_cache.value.shape[1]
        if cu_seqlen_prefill is not None:
            # prefill
            save_slots = block_tables
            fetch_slots = block_tables
            slots_size = save_slots.size(1)
            fetch_size = save_slots.size(1)
            torch.ops.my_ops.paged_attention(attn_output[1], query, key, value, kv_cache.key, kv_cache.value,
                                              cos, sin, input_lengths, cache_lengths, save_slots, fetch_slots, mask,
                                              value.size(-1), slots_size, fetch_size, max_s, block_size, self.softmax_scale, 2)
        else :
            # decode
            save_slots = slots.unsqueeze(1)
            fetch_slots = block_tables
            torch.ops.my_ops.llama_attention(attn_output[1], query, key, value, kv_cache.key, kv_cache.value,
                                             cos, sin, input_lengths+cache_lengths, save_slots, fetch_slots, mask,
                                             block_tables.size(1), max_s, block_size, self.softmax_scale, 3)
        if self.quantized:
            out = self.o_proj(attn_output[1].view(-1, self.num_heads * self.head_size), output=attn_output[2])
        else:
            out = self.o_proj(attn_output[1].view(-1, self.num_heads * self.head_size), output=attn_output[2])
        return out

class SophLlamaMLP(nn.Module):
    def __init__(self, prefix, config, weights, index):
        super().__init__()

        self.quantized = config.quantize
        if config.quantize:
            assert isinstance(weights.weights_loader, GPTQWeightsLoader)
            # bits, groupsize, _, _ = weights.weights_loader._get_gptq_params(weights)
            self.bits = weights.weights_loader.bits
            self.groupsize = weights.weights_loader.groupsize
            #decode
            self.up_qweight = weights.get_sharded(f"{prefix}.up_proj.qweight",dim = 0, to_dtype=False)
            self.up_qzeros = weights.get_sharded(f"{prefix}.up_proj.qzeros",dim = 0, to_dtype=False)
            self.up_scales = weights.get_sharded(f"{prefix}.up_proj.scales",dim = 0, to_dtype=False)
            self.gate_qweight = weights.get_sharded(f"{prefix}.gate_proj.qweight",dim = 0, to_dtype=False)
            self.gate_qzeros = weights.get_sharded(f"{prefix}.gate_proj.qzeros",dim = 0, to_dtype=False)
            self.gate_scales = weights.get_sharded(f"{prefix}.gate_proj.scales",dim = 0, to_dtype=False)
            self.down_qweight = weights.get_sharded(f"{prefix}.down_proj.qweight",dim = 0, to_dtype=False)
            self.down_qzeros = weights.get_sharded(f"{prefix}.down_proj.qzeros",dim = 0, to_dtype=False)
            self.down_scales = weights.get_sharded(f"{prefix}.down_proj.scales",dim = 0, to_dtype=False)
        else:
            self.up_weight = weights.get_sharded(f"{prefix}.up_proj.weight", dim=0)
            self.gate_weight = weights.get_sharded(f"{prefix}.gate_proj.weight", dim=0)
            self.down_weight = weights.get_sharded(f"{prefix}.down_proj.weight", dim=1).transpose(0,1).contiguous()

        self.process_group = weights.process_group


    def forward(self, x, output):

        if self.quantized:
            torch.ops.my_ops.llama_mlp_gptq_forward(x,
                                                    self.up_qweight, self.up_qzeros, self.up_scales,
                                                    self.gate_qweight, self.gate_qzeros, self.gate_scales,
                                                    self.down_qweight, self.down_qzeros, self.down_scales,
                                                    self.groupsize,
                                                    self.bits,
                                                    output)
        else:
            torch.ops.my_ops.llama_mlp_forward(x, self.up_weight, self.gate_weight, self.down_weight, None, None, None, None, None, None, output, False)
        if self.process_group.size() > 1:
            torch.distributed.all_reduce(output, group=self.process_group)
        return output

class FlashLlamaLayer(nn.Module):
    def __init__(self, index, prefix, config, weights):
        super().__init__()
        logger.info(f'Init model layers {index}...')
        self.self_attn = FlashLlamaAttention(
                index=index,
                prefix=f"{prefix}.self_attn",
                config=config,
                weights=weights,
            )
        self.mlp = SophLlamaMLP(
            prefix=f"{prefix}.mlp", config=config, weights=weights, index=index
        )

        self.input_layernorm_soph = SophLlamaRMSNorm(
            prefix=f"{prefix}.input_layernorm", weights=weights, eps=config.rms_norm_eps
        )

        self.post_attention_layernorm_soph = SophLlamaRMSNorm(
            prefix=f"{prefix}.post_attention_layernorm",
            weights=weights,
            eps=config.rms_norm_eps,
        )

    def forward(
        self,
        hidden_states,
        residual,
        cos,
        sin,
        cu_seqlen_prefill,
        kv_cache,
        block_tables,
        slots,
        input_lengths,
        cache_lengths,
        max_s,
        adapter_data,
        mask,
        attn_buffer,
        mlp_buffer,
        rms_buffer
    ):
        # logger.debug(f'Enter FlashLlamaLayer...')
        res = self.input_layernorm_soph(rms_buffer, hidden_states, residual)
        # logger.debug(f'After input_layernorm_soph, <normed_hidden_states> shape: {rms_buffer.shape}')

        # Self Attention
        attn_output = self.self_attn(
            rms_buffer,
            cos,
            sin,
            cu_seqlen_prefill,
            kv_cache,
            block_tables,
            slots,
            input_lengths,
            cache_lengths,
            max_s,
            adapter_data,
            mask,
            attn_buffer
        )
        # logger.debug(f'After self_attn, <attn_output> shape: {attn_output.shape}')

        attn_res = self.post_attention_layernorm_soph(
            rms_buffer, attn_output, res
        )
        # logger.debug(f'After post_attention_layernorm_soph, <normed_attn_res_output> shape: {attn_res.shape}')

        self.mlp(rms_buffer, mlp_buffer)
        # logger.debug(f'After mlp_soph, <mlp_buffer> shape: {mlp_buffer.shape}')

        return mlp_buffer, attn_res

# @torch_tpu.jit
# @ppl.jit
# def embedding_ppl_kernel(ptr_out, ptr_param, ptr_index,
#   outer_num:pl.constexpr, inner_num:pl.constexpr, select_num:pl.constexpr, index_num:pl.constexpr):
#     core_idx = pl.get_core_index()
#     core_num = pl.get_core_num()

#     output_shape = [1,1,index_num,inner_num]
#     param_shape = [1,1,select_num,inner_num]
#     index_shape = [1,1,index_num,1]

#     ptr_index.set_dtype(pl.pu32_t)

#     output_g = pl.gtensor(output_shape, pl.GLOBAL, ptr_out)
#     param_g = pl.gtensor(param_shape, pl.GLOBAL, ptr_param)
#     index_g = pl.gtensor(index_shape, pl.GLOBAL, ptr_index)

#     if (select_num < inner_num):
#       inner_slice = pl.cast((inner_num  + core_num - 1) // core_num, pl.int32)
#       real_inner_slice = min(inner_slice, inner_num - core_idx * inner_slice)
#       if real_inner_slice > 0:
#         output_slice_shape = [1,1,index_num, real_inner_slice]
#         param_slice_shape = [1,1,select_num,real_inner_slice]
#         offset = [0,0,0,core_idx * inner_slice]


#         pl.dma.gather_h(output_g.sub_view(output_slice_shape, offset), param_g.sub_view(param_slice_shape, offset), index_g, 0)
#     else:
#       index_slice = pl.cast((index_num + core_num - 1) // core_num, pl.int32)
#       allocated_core = pl.cast((index_num + index_slice - 1) // index_slice, pl.int32)
#       real_index_slice = min(index_slice, index_num - core_idx * index_slice)

#       if core_idx < allocated_core:
#         output_slice_shape = [1,1,real_index_slice,inner_num]
#         index_slice_shape = [1,1,real_index_slice,1]
#         offset = [0,0,core_idx * index_slice,0]

#         pl.dma.gather_h(output_g.sub_view(output_slice_shape, offset), param_g, index_g.sub_view(index_slice_shape, offset))
class SophTensorEmbedding(nn.Module):
    def __init__(self, prefix: str, weights):
        super().__init__()
        self.weight = weights.get_tensor(f"{prefix}.weight")
    
    # def embedding_kernel(self, input, weight):
    #     module = ppl.pl_extension.load("embedding.pl", "embedding_kernel")
    #     in_shape = input.shape
    #     weight_shape = weight.shape
    #     out_shape = (in_shape[0], weight_shape[1])

    #     out_num = 1
    #     inner_num = weight_shape[1]
    #     select_num = weight_shape[0]
    #     index_num = in_shape[0]

    #     out = torch.empty(out_shape, dtype = weight.dtype, device = input.device)
    #     torch_tpu.CallCppDynLib(module[1], "embedding_kernel", out, weight, input ,out_num, inner_num, select_num, index_num, 0)
    #     print("ppl c++ interface")
    #     return out

    # def embedding_kernel_python(self, input, weight):
    #     # need export CHIP=bm1690
    #     in_shape = input.shape
    #     weight_shape = weight.shape
    #     out_shape = (in_shape[0], weight_shape[1])

    #     out_num = 1
    #     inner_num = weight_shape[1]
    #     select_num = weight_shape[0]
    #     index_num = in_shape[0]

    #     out = torch.empty(out_shape, dtype = weight.dtype, device = input.device)
    #     embedding_ppl_kernel[(8,)](out, weight, input, out_num, inner_num, select_num, index_num)
    #     print("ppl python interface")
    #     return out

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        out = torch.nn.functional.embedding(input, self.weight)
        # out = self.embedding_kernel(input, self.weight)
        # out = self.embedding_kernel_python(input, self.weight)

        return out


class FlashLlamaModel(torch.nn.Module):
    def __init__(self, prefix, config, weights):
        super().__init__()

        process_group = weights.process_group
        self.tp_rank = process_group.rank()
        self.tp_world_size = process_group.size()
        # NOTE: accept prefix input for llava-next
        self.embed_tokens = SophTensorEmbedding(
            prefix="model.embed_tokens"  if not prefix else f"{prefix}.model.embed_tokens", weights=weights
        )
        if soph_config.DEBUG_MODE:
            config.num_hidden_layers = soph_config.DEBUG_HIDDEN_LAYERS
        self.layers = nn.ModuleList()
        with no_fp8(weights):
            self.layers.append(
                FlashLlamaLayer(
                    index=0,
                    prefix=(
                        "model.layers.0" if not prefix else f"{prefix}.model.layers.0"
                    ),
                    config=config,
                    weights=weights,
                )
            )

        self.layers.extend(
            [
                FlashLlamaLayer(
                    index=layer_id,
                    prefix=(
                        f"model.layers.{layer_id}"
                        if not prefix
                        else f"{prefix}.model.layers.{layer_id}"
                    ),
                    config=config,
                    weights=weights,
                )
                # Skip first and last layers
                for layer_id in range(1, config.num_hidden_layers - 1)
                # layer_id range modified for quick test
                #for layer_id in range(1, 2)
            ]
        )

        if config.num_hidden_layers > 1:
            with no_fp8(weights):
                last_layer_id = config.num_hidden_layers - 1
                self.layers.append(
                    FlashLlamaLayer(
                        index=last_layer_id,
                        prefix=(
                            f"model.layers.{last_layer_id}"
                            if not prefix
                            else f"{prefix}.model.layers.{last_layer_id}"
                        ),
                        config=config,
                        weights=weights,
                    )
                )
        self.norm_soph = SophLlamaRMSNorm(prefix="model.norm" if not prefix else f"{prefix}.model.norm", weights=weights, eps=config.rms_norm_eps)

        self.gradient_checkpointing = False

        self.head_size = self.layers[0].self_attn.head_size
        self.num_heads = self.layers[0].self_attn.num_heads
        self.num_key_value_heads = self.layers[0].self_attn.num_key_value_heads

        self.rotary_emb = PositionRotaryEmbedding.static(
            config=config,
            dim=self.head_size,
            base=config.rope_theta,
            device=weights.device,
        )
        self.mlp_buffer  = None
        self.attn_buffer = None
        self.rms_buffer  = None
    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seqlen_prefill: Optional[torch.Tensor],
        kv_cache: List[Tuple[torch.Tensor, torch.Tensor]],
        block_tables: torch.Tensor,
        slots: torch.Tensor,
        input_lengths: torch.Tensor,
        cache_lengths: torch.Tensor,
        max_s: int,
        true_max_s: int,
        prefill_cache_indices: Optional[torch.Tensor],
        adapter_data,
    ) -> torch.Tensor:
        # init some value may be used later
        default_device = inputs_embeds.device
        default_dtype = inputs_embeds.dtype
        residual = None
        if self.mlp_buffer is None or inputs_embeds.shape[0] != self.mlp_buffer.shape[0]:
            self.mlp_buffer = torch.empty_like(inputs_embeds)
            self.attn_buffer = []
            self.attn_buffer.append(inputs_embeds.new_empty(inputs_embeds.shape[0], (self.num_heads + 2 * self.num_key_value_heads) * self.head_size))
            self.attn_buffer.append(inputs_embeds.new_empty((inputs_embeds.shape[0], self.num_heads, self.head_size)))
            self.attn_buffer.append(torch.empty_like(inputs_embeds))
            self.rms_buffer = torch.empty_like(inputs_embeds)
        mlp_buffer = self.mlp_buffer
        rms_buffer = self.rms_buffer
        attn_buffer = self.attn_buffer
        hidden_states = inputs_embeds
        # Get rotary cos and sin for this forward
        # Avoid to index in each layer
        cos, sin = self.rotary_emb.get_cos_sin(
            position_ids, max_s, default_dtype
        )
        cos = cos.repeat(1, 1, 2).to(default_device)
        sin = sin.repeat(1, 1, 2).to(default_device)

        # mask
        mask = None     # do not generate mask, cause llama_attention generate mask in kernel
        # if cu_seqlen_prefill is not None:
        #     mask = torch.triu(torch.full((max_s, max_s), float('-inf'), dtype=default_dtype), diagonal=1).to(default_device)

        for i, layer in enumerate(self.layers):
            # logger.debug(f'Forwarding FlashLlamaLayer {i}...')
            os.environ['LAYER_IDX'] = str(i)
            hidden_states, residual = layer(
                hidden_states,
                residual,
                cos,
                sin,
                cu_seqlen_prefill,
                kv_cache[i],
                block_tables,
                slots,
                input_lengths,
                cache_lengths,
                max_s,
                adapter_data,
                mask,
                attn_buffer,
                mlp_buffer,
                rms_buffer,
            )

        self.norm_soph(rms_buffer, hidden_states, residual)

        return rms_buffer


class FlashLlamaForCausalLM(torch.nn.Module):
    def __init__(self, prefix: str, config, weights):
        super().__init__()

        with no_fp8(weights):
            # NOTE: modify prefix for llava-next
            self.embed_tokens = SophTensorEmbedding(
                prefix="model.embed_tokens" if not prefix else f"{prefix}.model.embed_tokens", weights=weights
            )
        self.model = FlashLlamaModel(prefix, config, weights)
        if config.tie_word_embeddings:
            suffix = "model.embed_tokens"
        else:
            suffix = "lm_head"

        with no_fp8(weights):
            self.lm_head = SpeculativeHead.load(
                config,
                prefix=suffix if not prefix else f"{prefix}.{suffix}",
                weights=weights,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seqlen_prefill: Optional[torch.Tensor],
        kv_cache: List[Tuple[torch.Tensor, torch.Tensor]],
        block_tables: torch.Tensor,
        slots: torch.Tensor,
        seqlen: torch.Tensor,
        max_s: int,
        prefill_cache_indices: Optional[torch.Tensor] = None,
        lm_head_indices: Optional[torch.Tensor] = None,
        adapter_data: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        input_lengths = seqlen.input_lengths if isinstance(seqlen, Seqlen) else seqlen
        cache_lengths = seqlen.cache_lengths if isinstance(seqlen, Seqlen) else seqlen

        inputs_embeds = self.embed_tokens(input_ids)
        hidden_states = self.model(
            inputs_embeds,
            position_ids,
            cu_seqlen_prefill,
            kv_cache,
            block_tables,
            slots,
            input_lengths,
            cache_lengths,
            max_s,
            true_max_s=max_s,
            prefill_cache_indices=prefill_cache_indices,
            adapter_data=adapter_data,
        )
        if lm_head_indices is not None:
            hidden_states = hidden_states[lm_head_indices]
        logits, speculative_logits = self.lm_head(hidden_states)
        return logits, speculative_logits
