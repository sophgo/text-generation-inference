# coding=utf-8
# Copyright 2023, 2024 DeepSeek-AI and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from typing import List, Optional, Tuple, Type

import torch
import torch.distributed
from torch import nn
from transformers.activations import ACT2FN
from transformers.configuration_utils import PretrainedConfig
# from text_generation_server.layers.layernorm import FastRMSNorm

from text_generation_server.layers import (
    SpeculativeHead,
    TensorParallelColumnLinear,
    TensorParallelRowLinear,
    get_linear,
)
from text_generation_server.layers.attention import Seqlen
from text_generation_server.layers.attention.kv_cache import KVCache, get_kv_scales
from text_generation_server.layers.rotary import PositionRotaryEmbedding, get_mscale
from text_generation_server.utils.import_utils import SYSTEM
from text_generation_server.utils.weights import Weights

import math
import numpy as np
import torch.nn.functional as F
from loguru import logger
import os
import time
import soph_config
import torch_tpu
import psutil
from text_generation_server.layers.gptq import (
    GPTQWeightsLoader, GPTQWeight
)

if SYSTEM == "rocm":
    try:
        import vllm._custom_ops as ops
    except Exception as e:
        raise ImportError(f"Could not load `vllm._custom_ops`. Full error: {e}")

# Copied from transformers.models.llama.modeling_llama.rotate_half
def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


# Copied from transformers.models.llama.modeling_llama.apply_rotary_pos_emb
def apply_rotary_pos_emb(q, k, cos, sin, position_ids, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`):
            The position indices of the tokens corresponding to the query and key tensors. For example, this can be
            used to pass offsetted position ids when working with a KV-cache.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    # cos = cos[position_ids].unsqueeze(unsqueeze_dim)
    # sin = sin[position_ids].unsqueeze(unsqueeze_dim)

    b, h, s, d = q.shape
    q = q.view(b, h, s, d // 2, 2).transpose(4, 3).reshape(b, h, s, d)

    b, h, s, d = k.shape
    k = k.view(b, h, s, d // 2, 2).transpose(4, 3).reshape(b, h, s, d)

    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class DeepseekV2Config(PretrainedConfig):
    def __init__(
        self,
        vocab_size=102400,
        hidden_size=4096,
        intermediate_size=11008,
        moe_intermediate_size=1407,
        num_hidden_layers=30,
        num_attention_heads=32,
        num_key_value_heads=32,
        n_shared_experts=2,
        n_routed_experts=160,
        ep_size=1,
        routed_scaling_factor=1.0,
        kv_lora_rank=512,
        q_lora_rank=1536,
        qk_rope_head_dim=64,
        v_head_dim=128,
        qk_nope_head_dim=128,
        topk_method="gready",
        n_group=8,
        topk_group=3,
        num_experts_per_tok=6,
        moe_layer_freq=1,
        first_k_dense_replace=0,
        norm_topk_prob=False,
        scoring_func="softmax",
        aux_loss_alpha=0.001,
        seq_aux=True,
        hidden_act="silu",
        max_position_embeddings=2048,
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        use_cache=True,
        pad_token_id=None,
        bos_token_id=100000,
        eos_token_id=100001,
        pretraining_tp=1,
        tie_word_embeddings=False,
        rope_theta=10000.0,
        rope_scaling=None,
        attention_bias=False,
        attention_dropout=0.0,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.n_shared_experts = n_shared_experts
        self.n_routed_experts = n_routed_experts
        self.ep_size = ep_size
        self.routed_scaling_factor = routed_scaling_factor
        self.kv_lora_rank = kv_lora_rank
        self.q_lora_rank = q_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.qk_nope_head_dim = qk_nope_head_dim
        self.topk_method = topk_method
        self.n_group = n_group
        self.topk_group = topk_group
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_layer_freq = moe_layer_freq
        self.first_k_dense_replace = first_k_dense_replace
        self.norm_topk_prob = norm_topk_prob
        self.scoring_func = scoring_func
        self.aux_loss_alpha = aux_loss_alpha
        self.seq_aux = seq_aux
        # for backward compatibility
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads

        self.num_key_value_heads = num_key_value_heads
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.pretraining_tp = pretraining_tp
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout

        tie_word_embeddings = kwargs.pop("tie_word_embeddings", False)
        if tie_word_embeddings:
            raise ValueError(
                "tie_word_embeddings is not supported for Deepseek V2 models."
            )

        if ep_size != 1:
            raise ValueError(
                f"Currently only ep_size == 1 is supported for Deepseek V2 models, was {ep_size}"
            )

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


class MoEGate(nn.Module):
    def __init__(self, prefix, config, weights):
        super().__init__()
        self.config = config
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        self.routed_scaling_factor = config.routed_scaling_factor
        self.scoring_func = config.scoring_func
        self.alpha = config.aux_loss_alpha
        self.seq_aux = config.seq_aux
        self.topk_method = config.topk_method
        self.n_group = config.n_group
        self.topk_group = config.topk_group

        # topk selection algorithm
        self.norm_topk_prob = config.norm_topk_prob
        self.gating_dim = config.hidden_size
        # gate weight
        weight = weights.get_tensor(f"{prefix}.weight")
        self.weight = nn.Parameter(weight)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        import torch.nn.init as init

        init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, hidden_states):
        bsz = 1
        seq_len, h = hidden_states.shape
        ### compute gating score
        hidden_states = hidden_states.view(-1, h)
        logits = F.linear(
            hidden_states.type(torch.float32), self.weight.type(torch.float32), None
        )
        if self.scoring_func == "softmax":
            scores = logits.softmax(dim=-1, dtype=torch.float32)
        else:
            raise NotImplementedError(
                f"insupportable scoring function for MoE gating: {self.scoring_func}"
            )

        ### select top-k experts
        if self.topk_method == "greedy":
            topk_weight, topk_idx = torch.topk(
                scores, k=self.top_k, dim=-1, sorted=False
            )
        elif self.topk_method == "group_limited_greedy":
            group_scores = (
                scores.view(bsz * seq_len, self.n_group, -1).max(dim=-1).values
            )  # [n, n_group]
            group_idx = torch.topk(
                group_scores, k=self.topk_group, dim=-1, sorted=False
            )[
                1
            ]  # [n, top_k_group]
            group_mask = torch.zeros_like(group_scores)  # [n, n_group]
            group_mask.scatter_(1, group_idx, 1)  # [n, n_group]
            score_mask = (
                group_mask.unsqueeze(-1)
                .expand(
                    bsz * seq_len, self.n_group, self.n_routed_experts // self.n_group
                )
                .reshape(bsz * seq_len, -1)
            )  # [n, e]
            tmp_scores = scores.masked_fill(~score_mask.bool(), 0.0)  # [n, e]
            topk_weight, topk_idx = torch.topk(
                tmp_scores, k=self.top_k, dim=-1, sorted=False
            )

        ### norm gate to sum 1
        if self.top_k > 1 and self.norm_topk_prob:
            denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
            topk_weight = topk_weight / denominator
        else:
            topk_weight = topk_weight * self.routed_scaling_factor
        ### expert-level computation auxiliary loss
        if self.training and self.alpha > 0.0:
            scores_for_aux = scores
            aux_topk = self.top_k
            # always compute aux loss based on the naive greedy topk method
            topk_idx_for_aux_loss = topk_idx.view(bsz, -1)
            if self.seq_aux:
                scores_for_seq_aux = scores_for_aux.view(bsz, seq_len, -1)
                ce = torch.zeros(
                    bsz, self.n_routed_experts, device=hidden_states.device
                )
                ce.scatter_add_(
                    1,
                    topk_idx_for_aux_loss,
                    torch.ones(bsz, seq_len * aux_topk, device=hidden_states.device),
                ).div_(seq_len * aux_topk / self.n_routed_experts)
                aux_loss = (ce * scores_for_seq_aux.mean(dim=1)).sum(
                    dim=1
                ).mean() * self.alpha
            else:
                mask_ce = F.one_hot(
                    topk_idx_for_aux_loss.view(-1), num_classes=self.n_routed_experts
                )
                ce = mask_ce.float().mean(0)
                Pi = scores_for_aux.mean(0)
                fi = ce * self.n_routed_experts
                aux_loss = (Pi * fi).sum() * self.alpha
        else:
            aux_loss = None
        return topk_idx, topk_weight, aux_loss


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
    

class DeepseekV2Attention(torch.nn.Module):
    def __init__(
        self,
        prefix: str,
        config,
        weights: Weights,
    ):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.hidden_size = config.hidden_size
        self.kv_lora_rank = config.kv_lora_rank
        self.q_lora_rank = config.q_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.head_size = config.qk_nope_head_dim + config.qk_rope_head_dim
        self.value_head_size = config.v_head_dim
        self.head_pad_size = max(self.head_size, self.value_head_size)

        self.rotary_emb = PositionRotaryEmbedding.static(
            config=config,
            dim=self.qk_rope_head_dim,
            base=config.rope_theta,
            device=weights.device,
        )

        mscale = get_mscale(
            self.rotary_emb.scaling_factor, self.rotary_emb.mscale_all_dim
        )
        self.softmax_scale = self.head_size**-0.5 * mscale * mscale

        if self.num_heads % weights.process_group.size() != 0:
            raise ValueError(
                f"`num_heads` must be divisible by `num_shards` (got `num_heads`: {self.num_heads} "
                f"and `num_shards`: {weights.process_group.size()}"
            )
        self.num_heads = self.num_heads // weights.process_group.size()
        self.num_key_value_heads = (
            config.num_key_value_heads // weights.process_group.size()
        )

        if self.q_lora_rank is None:
            self.q_proj = TensorParallelColumnLinear.load(
                config,
                prefix=f"{prefix}.q_proj",
                weights=weights,
                bias=config.attention_bias,
            )
        else:
            self.q_a_proj = get_linear(
                weight=weights.get_weights(f"{prefix}.q_a_proj"),
                bias=(
                    weights.get_tensor(f"{prefix}.q_a_proj.bias")
                    if config.attention_bias
                    else None
                ),
            )

            self.q_a_layernorm = SophLlamaRMSNorm(
            prefix=f"{prefix}.q_a_layernorm", weights=weights, eps=config.rms_norm_eps
            )
        
            self.q_b_proj = TensorParallelColumnLinear.load(
                config,
                prefix=f"{prefix}.q_b_proj",
                weights=weights,
                bias=config.attention_bias,
            )

        self.kv_a_proj_with_mqa = get_linear(
            weight=weights.get_weights(f"{prefix}.kv_a_proj_with_mqa"),
            bias=(
                weights.get_tensor(f"{prefix}.kv_a_proj_with_mqa.bias")
                if config.attention_bias
                else None
            ),
        )

        self.kv_scales = get_kv_scales(weights, f"{prefix}")

        self.kv_a_layernorm = SophLlamaRMSNorm(
            prefix=f"{prefix}.kv_a_layernorm", weights=weights, eps=config.rms_norm_eps
        )

        self.kv_b_proj = TensorParallelColumnLinear.load(
            config,
            prefix=f"{prefix}.kv_b_proj",
            weights=weights,
            bias=config.attention_bias,
        )

        self.o_proj = TensorParallelRowLinear.load(
            config,
            prefix=f"{prefix}.o_proj",
            weights=weights,
            bias=False,
        )
        self.num_groups = self.num_heads // self.num_key_value_heads
        self.kv_head_mapping = torch.arange(
            0, self.num_key_value_heads, dtype=torch.int32, device=weights.device
        ).repeat_interleave(self.num_groups)
        self.quantized = config.quantize

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlen_prefill: torch.Tensor,
        kv_cache: KVCache,
        block_tables: torch.Tensor,
        slots: torch.Tensor,
        input_lengths,
        max_s: int,
        mask,
        attention_output,
    ):
        if self.q_lora_rank is None:
            query = self.q_proj(hidden_states)
        else:
            query = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states))[0])
        query = query.view(-1, self.num_heads, self.head_size)

        _, query_pe = torch.split(
            query, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        )
        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        compressed_kv, key_pe = torch.split(
            compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )

        key_pe = key_pe.view(-1, 1, self.qk_rope_head_dim)
        # rmsnorm
        compressed_kv_norm = torch.empty_like(compressed_kv)
        self.kv_a_layernorm(compressed_kv_norm, compressed_kv.contiguous())
        # kv_b_proj
        kv = self.kv_b_proj(compressed_kv_norm).view(
            -1, self.num_key_value_heads, self.qk_nope_head_dim + self.value_head_size
        )

        key_nope, value = torch.split(
            kv, [self.qk_nope_head_dim, self.value_head_size], dim=-1
        )

        batch_size, heads, head_dim = query_pe.shape
        query_pe = (
            query_pe.view(batch_size, heads, head_dim // 2, 2)
            .transpose(2, 3)
            .reshape(batch_size, heads, head_dim)
        )
        batch_size, heads, head_dim = key_pe.shape
        key_pe = (
            key_pe.view(batch_size, heads, head_dim // 2, 2)
            .transpose(2, 3)
            .reshape(batch_size, heads, head_dim)
        )
        # not supported
        # self.rotary_emb(query_pe, key_pe, cos, sin)
        
        query[..., self.qk_nope_head_dim :] = query_pe
        key = torch.empty_like(query)
        # import pdb
        # pdb.set_trace()
        error =  key[..., : self.qk_nope_head_dim].to('cpu') - key_nope.to('cpu')
        key[..., : self.qk_nope_head_dim] = key_nope
        key[..., self.qk_nope_head_dim :] = key_pe

        error =  key[..., : self.qk_nope_head_dim].to('cpu') - key_nope.to('cpu')
        print("***error****",error)
        print(key.data_ptr())
        print(key_pe.data_ptr())
        print(key_nope.data_ptr())
        # We need to pad the heads because Flash Attention does not support
        # qk and v with different head sizes.
        query = torch.nn.functional.pad(
            query, (0, self.head_pad_size - self.head_size), value=0
        )
        key = torch.nn.functional.pad(
            key, (0, self.head_pad_size - self.head_size), value=0
        )
        # not supported on tpu?
        value = torch.nn.functional.pad(
            value.to('cpu'), (0, self.head_pad_size - self.value_head_size), value=0
        ).to(query.device)

        
        block_size = kv_cache.value.shape[1]
        if cu_seqlen_prefill is not None:
            # prefill
            save_slots = block_tables
            fetch_slots = None
            torch.ops.my_ops.llama_attention(attention_output[1], query, key, value, kv_cache.key, kv_cache.value,
                                              cos, sin, input_lengths, save_slots, fetch_slots, mask,
                                              block_tables.size(1), max_s, block_size, self.softmax_scale, 2)
        else :
            # decode
            save_slots = slots.unsqueeze(1)
            fetch_slots = block_tables
            torch.ops.my_ops.llama_attention(attention_output[1], query, key, value, kv_cache.key, kv_cache.value,
                                             cos, sin, input_lengths, save_slots, fetch_slots, mask,
                                             block_tables.size(1), max_s, block_size, self.softmax_scale, 3)
        import pdb
        pdb.set_trace()
        # Remove padding.
        # attention_output[1] = attention_output[1][..., : self.value_head_size].contiguous()
        
        if self.quantized:
            out = self.o_proj(attention_output[1][..., : self.value_head_size].contiguous().view(-1, self.num_heads * self.value_head_size), 
                              output=attention_output[2])
        else: #normal
            out = self.o_proj(attention_output[1][..., : self.value_head_size].contiguous().view(-1, self.num_heads * self.value_head_size))
        return out


class DeepseekV2MLP(nn.Module):
    def __init__(self, prefix, config, weights):
        super().__init__()
        self.quantized = config.quantize
        if config.quantize:
            assert isinstance(weights.weights_loader, GPTQWeightsLoader)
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

    def forward(self, x, output, cu_seqlen_prefill):
        if self.quantized:
            torch.ops.my_ops.llama_mlp_gptq_forward(x,
                                                    self.up_qweight, self.up_qzeros, self.up_scales,
                                                    self.gate_qweight, self.gate_qzeros, self.gate_scales,
                                                    self.down_qweight, self.down_qzeros, self.down_scales,
                                                    self.groupsize,
                                                    self.bits,
                                                    output)
        else:
            torch.ops.my_ops.llama_mlp_forward(x, self.up_weight, self.gate_weight, self.down_weight, None, None, None, output, False)
        if self.process_group.size() > 1:
            torch.distributed.all_reduce(output, group=self.process_group)
        return output


class DeepseekV2MoE(nn.Module):
    def __init__(
        self,
        prefix,
        config: DeepseekV2Config,
        weights,
    ):
        super().__init__()

        self.hidden_dim = config.hidden_size
        self.moe_intermediate_size = (
            config.moe_intermediate_size // weights.process_group.size()
        )
        self.n_routed_experts = config.n_routed_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        # Gating
        self.gate = MoEGate(prefix=f"{prefix}.gate", config=config, weights=weights)
        # routed experts
        self.experts = nn.ModuleList([
            DeepseekV2MLP(
                prefix=f"{prefix}.experts.{idx}", 
                config=config, 
                weights=weights,
            )
            for idx in range(self.n_routed_experts)
        ])
        # shared experts
        if config.n_shared_experts is not None:
            self.shared_experts = DeepseekV2MLP(
                prefix=f"{prefix}.shared_experts",
                config=config,
                weights=weights,
            )
        else:
            self.shared_experts = None


        self.process_group = weights.process_group

    def forward(self, x: torch.Tensor, out: torch.Tensor, shared_output: torch.Tensor):
        # import pdb
        # pdb.set_trace()
        if self.shared_experts is not None:
            shared_output = self.shared_experts(x, shared_output, None)
        else:
            shared_output = None

        # routed experts
        topk_idx, topk_weight, aux_loss = self.gate(x)
        experts_hidden_states = torch.zeros(x.size(0), x.size(1), self.num_experts_per_tok).to(x.dtype).to(x.device)
        expert_mask = torch.nn.functional.one_hot(topk_idx.to('cpu'), num_classes=self.n_routed_experts).permute(2, 1, 0)
        for expert_idx in range(self.n_routed_experts):
            idx, top_x = torch.where(expert_mask[expert_idx])
            # if expert_idx == 0:
            #     torch_tpu.tpu.synchronize()
            if top_x.size(0):
                expert_layer = self.experts[expert_idx]
                top_x_numpy = top_x.numpy()
                idx_numpy = idx.numpy()
                num = top_x.shape[0]
                current_state = x[top_x_numpy]
                expert_output = torch.empty_like(current_state) if np.any(top_x_numpy) else x[:1]
                current_hidden_states = expert_layer(current_state, expert_output[0:num,:], None)
                for i, topx_value in enumerate(top_x_numpy):
                    experts_hidden_states[top_x_numpy[i], :, idx_numpy[i]] = current_hidden_states[i, :]
        out = torch.einsum('ijk,ijk->ij', experts_hidden_states, topk_weight[:,None,:].to(x.dtype))

        if shared_output is not None:
            out += shared_output
        # Reduce sum
        if self.process_group.size() > 1:
            torch.distributed.all_reduce(out, group=self.process_group)

        return out.view(*x.shape)


class DeepseekV2Layer(nn.Module):
    def __init__(self, prefix, layer_id, config, weights):
        super().__init__()
        logger.info(f'Init model layers {layer_id}...')
        prefix = f"{prefix}.layers.{layer_id}"

        self.self_attn = DeepseekV2Attention(
            prefix=f"{prefix}.self_attn",
            config=config,
            weights=weights,
        )

        if (
            config.n_routed_experts is not None
            and layer_id >= config.first_k_dense_replace
            and layer_id % config.moe_layer_freq == 0
        ):
            self.mlp = DeepseekV2MoE(f"{prefix}.mlp", config, weights)
        else:
            self.mlp = DeepseekV2MLP(
                prefix=f"{prefix}.mlp",
                config=config,
                weights=weights,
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
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlen_prefill: torch.Tensor,
        kv_cache,
        block_tables: torch.Tensor,
        slots: torch.Tensor,
        input_lengths,
        max_s: int,
        mask,
        attn_buffer,
        mlp_buffer,
        shared_mlp_buffer,
        rms_buffer
    ):
        res = self.input_layernorm_soph(rms_buffer, hidden_states, residual)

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
            max_s,
            mask,
            attn_buffer
        )
        # import pdb
        # pdb.set_trace()
        # faster post attention rms norm
        attn_res = self.post_attention_layernorm_soph(
            rms_buffer, attn_output, res
        )
        # import pdb
        # pdb.set_trace()
        self.mlp(rms_buffer, mlp_buffer, shared_mlp_buffer)

        return mlp_buffer, attn_res


class SophTensorEmbedding(nn.Module):
    def __init__(self, prefix: str, weights):
        super().__init__()
        self.weight = weights.get_tensor(f"{prefix}.weight")

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        out = torch.nn.functional.embedding(input, self.weight)

        return out
    

class DeepseekV2Model(torch.nn.Module):
    def __init__(self, prefix: str, config, weights: Weights):
        super().__init__()

        self.embed_tokens = SophTensorEmbedding(
            prefix=f"{prefix}.embed_tokens", weights=weights
        )

        self.layers = nn.ModuleList(
            [
                DeepseekV2Layer(
                    prefix,
                    layer_id,
                    config,
                    weights,
                )
                for layer_id in range(config.num_hidden_layers)
            ]
        )
        
        self.norm_soph = SophLlamaRMSNorm(prefix=f"{prefix}.norm", weights=weights, eps=config.rms_norm_eps)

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
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seqlen_prefill: Optional[torch.Tensor],
        kv_cache: List[Tuple[torch.Tensor, torch.Tensor]],
        block_tables: torch.Tensor,
        slots: torch.Tensor,
        input_lengths: torch.Tensor,
        max_s: int,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        default_device = hidden_states.device
        default_dtype = hidden_states.dtype
        residual = None

        if self.mlp_buffer is None or hidden_states.shape[0] != self.mlp_buffer.shape[0]:
            self.mlp_buffer = torch.empty_like(hidden_states)
            self.shared_mlp_buffer = torch.empty_like(hidden_states)
            self.rms_buffer = torch.empty_like(hidden_states)
            self.attn_buffer = []
            self.attn_buffer.append(hidden_states.new_empty(hidden_states.shape[0], (self.num_heads + 2 * self.num_key_value_heads) * self.head_size))
            self.attn_buffer.append(hidden_states.new_empty((hidden_states.shape[0], self.num_heads, self.head_size)))
            self.attn_buffer.append(torch.empty_like(hidden_states))
        # import pdb
        # pdb.set_trace()
        mlp_buffer = self.mlp_buffer
        shared_mlp_buffer = self.shared_mlp_buffer
        rms_buffer = self.rms_buffer
        attn_buffer = self.attn_buffer

        # Get rotary cos and sin for this forward
        # Avoid to index in each layer
        cos, sin = self.rotary_emb.get_cos_sin(
            position_ids, max_s, default_dtype
        )
        cos = cos.repeat(1, 1, 2).to(default_device)
        sin = sin.repeat(1, 1, 2).to(default_device)

         # mask
        mask = None
        if cu_seqlen_prefill is not None:
            mask = torch.triu(torch.full((max_s, max_s), -65504.0, dtype=default_dtype), diagonal=1).to(default_device)

        residual = None
        # import pdb
        # pdb.set_trace()
        for i, layer in enumerate(self.layers):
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
                max_s,
                mask,
                attn_buffer,
                mlp_buffer,
                shared_mlp_buffer,
                rms_buffer,
            )

        self.norm_soph(rms_buffer, hidden_states, residual)

        return rms_buffer


class FlashDeepseekV2ForCausalLM(torch.nn.Module):
    def __init__(self, prefix: str, config, weights: Weights):
        super().__init__()

        self.model = DeepseekV2Model(
            "model" if not prefix else f"{prefix}.model", config, weights
        )
        self.lm_head = SpeculativeHead.load(
            config,
            prefix="lm_head" if not prefix else f"{prefix}.lm_head",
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
        seqlen: Seqlen,
        max_s: int,
        prefill_cache_indices: Optional[torch.Tensor],
        lm_head_indices: Optional[torch.Tensor] = None,
        adapter_data: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if input_ids.dtype != torch.int32:
            input_ids = input_ids.to(torch.int32)
        input_lengths = seqlen.input_lengths if isinstance(seqlen, Seqlen) else seqlen
        input_lengths = input_lengths.to('cpu')

        hidden_states = self.model(
            input_ids,
            position_ids,
            cu_seqlen_prefill,
            kv_cache,
            block_tables,
            slots,
            input_lengths,
            max_s,
        )
        if lm_head_indices is not None:
            hidden_states = hidden_states[lm_head_indices]
        logits, speculative_logits = self.lm_head(hidden_states)
        return logits, speculative_logits
