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
def apply_rotary_pos_emb(q, k, cos, sin):
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

class Timer:
    def __init__(self, name):
        self.start(name)

    def start(self, name):
        self.name = name
        torch_tpu.tpu.synchronize()
        self.start_time = time.time_ns()

    def end(self):
        torch_tpu.tpu.synchronize()
        end_time = time.time_ns()
        latency = (end_time - self.start_time) // 1e3
        logger.info(f'Time {self.name} {latency}us')

class DeepseekV3Config(PretrainedConfig):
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
        # gate weight
        weight = weights.get_tensor(f"{prefix}.weight")
        self.weight = nn.Parameter(weight)

    def forward(self, hidden_states):
        logits = torch.nn.functional.linear(hidden_states, self.weight)
        return logits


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

def get_linear_weight(weights, prefix):
    return weights.get_tensor(f"{prefix}.weight"), weights.get_tensor(f"{prefix}.weight_scale_inv")

class DeepseekV3Attention(torch.nn.Module):
    def __init__(
        self,
        prefix: str,
        config,
        weights: Weights,
    ):
        super().__init__()
        self.process_group = weights.process_group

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
        import soph_config
        if soph_config.SIMULATE_RANK_NUM > 1:
            self.num_heads = self.num_heads // soph_config.SIMULATE_RANK_NUM
            self.num_key_value_heads = (
                config.num_key_value_heads // soph_config.SIMULATE_RANK_NUM
            )
        else:
            self.num_heads = self.num_heads // weights.process_group.size()
            self.num_key_value_heads = (
                config.num_key_value_heads // weights.process_group.size()
            )

        self.weight_block_size = 128

        if self.q_lora_rank is None:
            self.q_proj = TensorParallelColumnLinear.load(
                config,
                prefix=f"{prefix}.q_proj",
                weights=weights,
                bias=config.attention_bias,
            )
        else:
            self.q_a_proj_weight = get_linear_weight(weights, f"{prefix}.q_a_proj")

            self.q_a_layernorm = SophLlamaRMSNorm(
            prefix=f"{prefix}.q_a_layernorm", weights=weights, eps=config.rms_norm_eps
            )
            self.q_b_proj = TensorParallelColumnLinear.load(
                config,
                prefix=f"{prefix}.q_b_proj",
                weights=weights,
                bias=config.attention_bias,
            )

            # load q-b fp8 weights and f16 scales, with parallel
            assert config.attention_bias is False
            self.q_b_weight = weights.get_weights_col(f"{prefix}.q_b_proj")

            # Deinterleave query PE AoT
            self.q_b_reordered = self.q_b_proj.linear.weight.clone()
            w = self.q_b_reordered.reshape(self.num_heads, self.head_size, -1)
            w_pe = w[:, self.qk_nope_head_dim:, :].reshape(self.num_heads, self.qk_rope_head_dim // 2, 2, -1)
            w[:, self.qk_nope_head_dim:, :] = w_pe.transpose(1, 2).reshape(
                self.num_heads, self.qk_rope_head_dim, -1)

        self.kv_a_proj_with_mqa = get_linear(
            weight=weights.get_weights(f"{prefix}.kv_a_proj_with_mqa"),
            bias=(
                weights.get_tensor(f"{prefix}.kv_a_proj_with_mqa.bias")
                if config.attention_bias
                else None
            ),
        )
        self.kv_a_proj_weight_nope, self.kv_a_proj_weight_pe = torch.split(
            self.kv_a_proj_with_mqa.weight, [self.kv_lora_rank, self.qk_rope_head_dim], dim=0)

        # Deinterleave key PE AoT
        self.kv_a_proj_weight_pe_reordered = self.kv_a_proj_weight_pe.clone()
        self.kv_a_proj_weight_pe_reordered = self.kv_a_proj_weight_pe_reordered.reshape(
            self.qk_rope_head_dim // 2, 2, -1).transpose(0, 1).reshape(
            self.qk_rope_head_dim, -1)
        self.kv_a_proj_weight_pe_reordered = self.kv_a_proj_weight_pe_reordered.repeat(self.num_heads, 1)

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
        self.kv_b_proj_k_weight, self.kv_b_proj_v_weight = [
            t.reshape(-1, self.kv_lora_rank) for t in torch.split(
                self.kv_b_proj.linear.weight.reshape(self.num_heads, -1, self.kv_lora_rank),
                [self.qk_nope_head_dim, self.value_head_size], dim=1)]

        # load kv-a fp8 weights and f16 scales, no parallel
        self.kv_a_weight_with_mqa = get_linear_weight(weights, f"{prefix}.kv_a_proj_with_mqa")
        # load kv-b fp8 weights and f16 scales, with parallel
        self.kv_b_weight = weights.get_weights_col(f"{prefix}.kv_b_proj")

        self.o_proj_weight = weights.get_weights_row(prefix=f"{prefix}.o_proj")
        self.num_groups = self.num_heads // self.num_key_value_heads
        self.kv_head_mapping = torch.arange(
            0, self.num_key_value_heads, dtype=torch.int32, device=weights.device
        ).repeat_interleave(self.num_groups)
        self.quantized = config.quantize

        self.max_seq_len = 0

        # register kv-cache buffer and pe-cache buffer, {batch, seqlen, kv_lora_rank}
        self.max_cache_size = 8192
        self.kv_cache = None
        self.pe_cache = None

    def update_buffer(self, seqlen, device):
        if seqlen <= self.max_seq_len:
            return
        self.max_seq_len = seqlen

        opts = dict(device=device, dtype=torch.bfloat16)
        self.lquery = torch.empty(self.max_seq_len, self.q_lora_rank, **opts)
        self.normed_lquery = torch.empty(self.max_seq_len, self.q_lora_rank, **opts)
        self.query = torch.empty(self.max_seq_len, self.num_heads * self.head_size, **opts)
        self.key = torch.empty(self.max_seq_len, self.num_heads, self.head_size, **opts)

        self.lkv_nope = torch.empty(self.max_seq_len, self.kv_lora_rank, **opts)
        self.normed_lkv_nope = torch.empty(self.max_seq_len, self.kv_lora_rank, **opts)
        self.key_pe = torch.empty(self.max_seq_len, self.num_heads * self.qk_rope_head_dim, **opts)
        self.key_nope = torch.empty(self.max_seq_len, self.num_heads * self.qk_nope_head_dim, **opts)
        self.lkv = torch.empty(self.max_seq_len, self.kv_lora_rank + self.qk_rope_head_dim, **opts)
        self.key_pe_nontile = torch.empty(self.max_seq_len, self.qk_rope_head_dim, **opts)

        self.value = torch.empty(self.max_seq_len, self.num_heads * self.value_head_size, **opts)
        self.paded_value = torch.zeros(
            self.max_seq_len, self.num_heads, self.head_size, device=device).to(**opts)

    def decode(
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
        seqlen = hidden_states.shape[0]
        lquery = attention_output["lquery"]# self.lquery[:seqlen]
        normed_lquery = attention_output["normed_lquery"]# self.normed_lquery[:seqlen]
        lkv = attention_output["lkv"]# self.lkv[:seqlen]
        normed_lkv_nope = attention_output["normed_lkv_nope"]# self.normed_lkv_nope[:seqlen]

        lkv_nope = attention_output["lkv_nope"]# self.lkv_nope[:seqlen]
        normed_lkv_nope = attention_output["normed_lkv_nope"]# self.normed_lkv_nope[:seqlen]
        key_pe = attention_output["key_pe_nontile"]# self.key_pe_nontile[:seqlen]

        if self.q_lora_rank is None:
            query = self.q_proj(hidden_states)
        else:
            torch.ops.my_ops.mm_w8a16_dq_forward(
                hidden_states,
                *self.q_a_proj_weight,
                lquery,
                self.weight_block_size)
            self.q_a_layernorm(normed_lquery, lquery)
            query = normed_lquery

        # kv-compress and k-pe
        torch.ops.my_ops.mm_w8a16_dq_forward(
            hidden_states,
            *self.kv_a_weight_with_mqa,
            lkv,
            self.weight_block_size)


        if seqlen > 1:
            lkv_nope.copy_(lkv[:, :self.kv_lora_rank])
            key_pe.copy_(lkv[:, self.kv_lora_rank:])
        else:
            lkv_nope = lkv[0, :self.kv_lora_rank]
            key_pe = lkv[0, self.kv_lora_rank:]

        self.kv_a_layernorm(normed_lkv_nope, lkv_nope)

        torch.ops.my_ops.latent_attention_fp8(
            attention_output["attn_out"],
            query,
            normed_lkv_nope,
            key_pe,
            self.q_b_weight.weight,
            self.kv_b_weight.weight,
            self.kv_cache,
            self.pe_cache,
            cos,
            sin,
            self.q_b_weight.weight_scale,
            self.kv_b_weight.weight_scale,
            mask,
            input_lengths - 1,
            self.num_heads,
            self.q_lora_rank,
            self.kv_lora_rank,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.value_head_size,
            max_s,
            self.weight_block_size,
            self.kv_cache.shape[1],
            self.softmax_scale,
            1)

        # output proj
        torch.ops.my_ops.mm_w8a16_dq_forward(
            attention_output["attn_out"].reshape(-1, self.num_heads * self.value_head_size),
            self.o_proj_weight.weight,
            self.o_proj_weight.weight_scale,
            attention_output["o_proj_out"],
            self.weight_block_size)

        if self.process_group.size() > 1:
            torch.distributed.all_reduce(attention_output["o_proj_out"], group=self.process_group)
        return attention_output["o_proj_out"]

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
        seqlen = hidden_states.shape[0]
        # self.update_buffer(seqlen, hidden_states.device)

        # register kv-cache buffer and pe-cache buffer, {batch, seqlen, kv_lora_rank}
        batch = input_lengths.shape[0]
        if self.kv_cache is None:
            self.kv_cache = torch.empty(batch, self.max_cache_size, self.kv_lora_rank,
                                        device=hidden_states.device, dtype=hidden_states.dtype)
            self.pe_cache = torch.empty(batch, self.max_cache_size, self.qk_rope_head_dim,
                                        device=hidden_states.device, dtype=hidden_states.dtype)

        lquery = attention_output["lquery"]# self.lquery[:seqlen]
        normed_lquery = attention_output["normed_lquery"]# self.normed_lquery[:seqlen]
        query = attention_output["query"]# self.query[:seqlen]
        lkv_nope = attention_output["lkv_nope"]# self.lkv_nope[:seqlen]
        normed_lkv_nope = attention_output["normed_lkv_nope"]# self.normed_lkv_nope[:seqlen]
        key_nope = attention_output["key_nope"]# self.key_nope[:seqlen]
        key_pe = attention_output["key_pe"]# self.key_pe[:seqlen]
        key = attention_output["key"]# self.key[:seqlen]
        value = attention_output["value"]# self.value[:seqlen]
        paded_value = attention_output["padded_value"]# self.paded_value[:seqlen]

        if cu_seqlen_prefill is None:
            return self.decode(
                hidden_states,
                cos,
                sin,
                cu_seqlen_prefill,
                kv_cache,
                block_tables,
                slots,
                input_lengths,
                max_s,
                mask,
                attention_output)

        if self.q_lora_rank is None:
            query = self.q_proj(hidden_states)
        else:
            torch.ops.my_ops.mm_w8a16_dq_forward(
                hidden_states, *self.q_a_proj_weight, lquery,
                self.weight_block_size)
            self.q_a_layernorm(normed_lquery, lquery)
            torch.matmul(normed_lquery, self.q_b_reordered.T, out=query)

        query = query.view(-1, self.num_heads, self.head_size)

        torch.matmul(hidden_states, self.kv_a_proj_weight_nope.T, out=lkv_nope)
        self.kv_a_layernorm(normed_lkv_nope, lkv_nope)
        torch.matmul(hidden_states, self.kv_a_proj_weight_pe_reordered.T, out=key_pe)

        torch.matmul(normed_lkv_nope, self.kv_b_proj_k_weight.T, out=key_nope)
        torch.matmul(normed_lkv_nope, self.kv_b_proj_v_weight.T, out=value)

        # RoPE in tgi
        #t = Timer('RoPE')
        key_pe = key_pe.reshape(-1, self.num_heads, self.qk_rope_head_dim)
        if seqlen > 1:
            _, query_pe = torch.split(
                query, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
            )
            query_pe, key_pe = apply_rotary_pos_emb(query_pe, key_pe, cos, sin)
            query[..., self.qk_nope_head_dim :] = query_pe
            sin = None
            cos = None

            # store kv-cache and pe-cache for decode
            if cu_seqlen_prefill is not None:
                start_pos = 0
                cache_lengths = input_lengths
                for b in range(batch):
                    cache_len = cache_lengths[b].item()
                    if cache_len > self.kv_cache.shape[1]:
                            raise ValueError(f"Cache length {cache_len} exceeds buffer size")
                    self.kv_cache[b:b+1, :cache_len].copy_(normed_lkv_nope[start_pos : start_pos + cache_len].unsqueeze(0))
                    self.pe_cache[b:b+1, :cache_len].copy_(key_pe[start_pos : start_pos + cache_len, 0, ...].unsqueeze(0))
                    start_pos += cache_len

        key[..., : self.qk_nope_head_dim] = key_nope.reshape(-1, self.num_heads, self.qk_nope_head_dim)
        key[..., self.qk_nope_head_dim :] = key_pe
        paded_value[..., :self.value_head_size] = value.reshape(-1, self.num_heads, self.value_head_size)

        #t.end()

        # We need to pad the heads because Flash Attention does not support
        # qk and v with different head sizes.

        block_size = kv_cache.value.shape[1]
        if cu_seqlen_prefill is not None:
            # prefill
            save_slots = block_tables
            fetch_slots = None
            torch.ops.my_ops.llama_attention(attention_output["padded_attn_out"], query, key, paded_value, kv_cache.key, kv_cache.value,
                                              None, None, input_lengths, save_slots, fetch_slots, mask,
                                              block_tables.size(1), max_s, block_size, self.softmax_scale, 2)
        else :
            # decode
            save_slots = slots.unsqueeze(1)
            fetch_slots = block_tables
            torch.ops.my_ops.paged_attention(attention_output["padded_attn_out"], query, key, paded_value, kv_cache.key, kv_cache.value,
                                             cos, sin, input_lengths, None, save_slots, fetch_slots, mask, self.qk_rope_head_dim,
                                             block_tables.size(1), block_tables.size(1), max_s, block_size, self.softmax_scale, 3)

        attention_output["attn_out"].copy_(attention_output["padded_attn_out"][..., : self.value_head_size])
        torch.ops.my_ops.mm_w8a16_dq_forward(
            attention_output["attn_out"].reshape(-1, self.num_heads * self.value_head_size),
            self.o_proj_weight.weight,
            self.o_proj_weight.weight_scale,
            attention_output["o_proj_out"],
            self.weight_block_size)

        if self.process_group.size() > 1:
            torch.distributed.all_reduce(attention_output["o_proj_out"], group=self.process_group)

        return attention_output["o_proj_out"]

class DeepseekV3MLP(nn.Module):
    def __init__(self, prefix, config, weights):
        super().__init__()
        self.process_group = weights.process_group
        self.up_weight = weights.get_sharded(f"{prefix}.up_proj.weight",dim = 0)
        self.up_scales = weights.get_sharded(f"{prefix}.up_proj.weight_scale_inv",dim = 0)
        self.gate_weight = weights.get_sharded(f"{prefix}.gate_proj.weight",dim = 0)
        self.gate_scales = weights.get_sharded(f"{prefix}.gate_proj.weight_scale_inv",dim = 0)

        down_proj = weights.get_sharded(f"{prefix}.down_proj.weight", dim=1)
        self.down_weight = down_proj.to('cpu').transpose(0,1).contiguous()
        self.down_scales = weights.get_sharded(f"{prefix}.down_proj.weight_scale_inv", dim = 1).transpose(0,1).contiguous()
        self.down_weight = self.down_weight.to(down_proj.device)
    def forward(self, x, output, *args):
        blocksize = 128
        # torch.ops.my_ops.deepseek_mlp_forward(x, self.gate_weight, self.up_weight, self.down_weight,
        #                                         self.gate_scales, self.up_scales, self.down_scales,
        #                                         None, None, None, output, blocksize, False)
        torch.ops.my_ops.mlp_w8a16_dq_forward(x, self.gate_weight, self.up_weight, self.down_weight,
                                                self.gate_scales, self.up_scales, self.down_scales,
                                                output, blocksize)
        # logger.info("***********after deepseek mlp****************")
        # logger.info(f"x:{x.to('cpu')}")
        # logger.info(f"output:{output.to('cpu')}")
        # logger.info(f"output:{output.shape}")

        return output


class DeepseekV3MoE(nn.Module):
    def __init__(
        self,
        prefix,
        config: DeepseekV3Config,
        weights,
    ):
        super().__init__()

        self.hidden_dim = config.hidden_size
        import soph_config
        if soph_config.SIMULATE_RANK_NUM > 1:
            self.moe_intermediate_size = (
            config.moe_intermediate_size // soph_config.SIMULATE_RANK_NUM
        )
        else:
            self.moe_intermediate_size = (
                config.moe_intermediate_size // weights.process_group.size()
            )
        self.n_routed_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob

        self.scoring_func = config.scoring_func
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.topk_method = config.topk_method
        self.routed_scaling_factor = config.routed_scaling_factor

        # Gating
        self.gate = MoEGate(prefix=f"{prefix}.gate", config=config, weights=weights)

        # Routed experts
        gate_weights = []
        gate_scales = []
        up_weights = []
        up_scales = []
        down_weights = []
        down_scales = []
        for idx in range(self.n_routed_experts):
            expert_prefix = f"{prefix}.experts.{idx}"

            up_weight = weights.get_sharded(f"{expert_prefix}.up_proj.weight",dim = 0)
            up_weights.append(up_weight)
            up_scale = weights.get_sharded(f"{expert_prefix}.up_proj.weight_scale_inv",dim = 0)
            up_scales.append(up_scale)

            gate_weight = weights.get_sharded(f"{expert_prefix}.gate_proj.weight",dim = 0)
            gate_weights.append(gate_weight)
            gate_scale = weights.get_sharded(f"{expert_prefix}.gate_proj.weight_scale_inv",dim = 0)
            gate_scales.append(gate_scale)

            down_proj = weights.get_sharded(f"{expert_prefix}.down_proj.weight", dim=1)
            down_proj_dtype = down_proj.dtype
            down_weight = down_proj.view(torch.int8).transpose(0,1).contiguous().view(down_proj_dtype)
            down_scale = weights.get_sharded(f"{expert_prefix}.down_proj.weight_scale_inv", dim=1).transpose(0,1).contiguous()
            down_weights.append(down_weight)
            down_scales.append(down_scale)

        def concat(tensors):
            origDtype = tensors[0].dtype
            origShape = tensors[0].shape
            acc = torch.empty(len(tensors), *origShape, dtype=origDtype, device=weights.device)
            for idx, t in enumerate(tensors):
                acc[idx] = t
            tensors.clear()
            return acc

        self.gate_weights = concat(gate_weights)
        self.gate_scales = concat(gate_scales)
        self.up_weights = concat(up_weights)
        self.up_scales = concat(up_scales)
        self.down_weights = concat(down_weights)
        self.down_scales = concat(down_scales)

        # shared experts
        if config.n_shared_experts is not None:
            self.shared_experts = DeepseekV3MLP(
                prefix=f"{prefix}.shared_experts",
                config=config,
                weights=weights,
            )
        else:
            self.shared_experts = None

        self.process_group = weights.process_group
        self.max_seq_len = 0

    def update_buffer(self, seqlen, device):
        if seqlen <= self.max_seq_len:
            return
        self.max_seq_len = seqlen

        opts = dict(device=device, dtype=torch.bfloat16)
        self.router_logits = torch.empty(self.max_seq_len, self.n_routed_experts, **opts)
        self.routing_weights = torch.empty(self.max_seq_len, self.top_k, **opts)
        self.selected_experts = torch.empty(self.max_seq_len, self.top_k, device=device, dtype=torch.int32)
        self.denominator = torch.empty(self.max_seq_len, 1, **opts)

    def forward(
        self,
        x: torch.Tensor,
        out: torch.Tensor,
        gathered_experts_out_buf: torch.Tensor,
        shared_expert_out_buf: torch.Tensor,
        default_device,
        default_dtype):

        seq_len, h = x.shape
        self.update_buffer(seq_len, x.device)
        router_logits = self.router_logits[:seq_len]
        routing_weights = self.routing_weights[:seq_len]
        selected_experts = self.selected_experts[:seq_len]
        denominator = self.denominator[:seq_len]

        torch.matmul(x, self.gate.weight.T, out=router_logits)

        if self.scoring_func == "sigmoid":
            torch.sigmoid(router_logits, out=router_logits)
        else:
            raise NotImplementedError(
                f"insupportable scoring function for MoE gating: {self.scoring_func}"
            )

        torch.topk(
            router_logits, k=self.top_k, dim=-1, sorted=False,
            out=(routing_weights, selected_experts))

        if self.shared_experts is not None:
            shared_output = self.shared_experts(x, shared_expert_out_buf)
        else:
            shared_output = None

        # gathered_experts_out_buf is of shape (seq x k x hs)
        output_sample = None
        input_sample = None
        selected_experts_middle = None
        routing_weights_middle = None
        num_select_experts = None

        block_size = 128
        num_experts = self.n_routed_experts
        num_experts_per_tok = self.top_k
        use_grouped_topk = True
        num_expert_group = self.n_group
        topk_group = self.topk_group
        torch.ops.my_ops.fused_moe_fused_experts(gathered_experts_out_buf, x,
                                                output_sample, input_sample,
                                                self.gate_weights, self.up_weights, self.down_weights,
                                                self.gate_scales, self.up_scales, self.down_scales,
                                                selected_experts, routing_weights,
                                                num_select_experts,
                                                selected_experts_middle, routing_weights_middle,
                                                block_size, num_experts, num_experts_per_tok,
                                                use_grouped_topk, num_expert_group, topk_group,
                                                None, None, None, False)

        if self.norm_topk_prob:
            torch.sum(routing_weights, dim=-1, keepdim=True, out=denominator) # + 1e-20
            torch.mul(routing_weights, self.routed_scaling_factor, out=routing_weights)
            torch.div(routing_weights, denominator, out=routing_weights)

        torch.bmm(gathered_experts_out_buf.transpose(-2, -1), routing_weights.unsqueeze(2), out=out.unsqueeze(2))
        if shared_output is not None:
            out += shared_output

        # Reduce sum
        if self.process_group.size() > 1:
            torch.distributed.all_reduce(out, group=self.process_group)

        return out

class DeepseekV3Layer(nn.Module):
    def __init__(self, prefix, layer_id, config, weights):
        super().__init__()
        logger.info(f'Init model layers {layer_id}...')
        prefix = f"{prefix}.layers.{layer_id}"

        self.self_attn = DeepseekV3Attention(
            prefix=f"{prefix}.self_attn",
            config=config,
            weights=weights,
        )

        if (
            config.n_routed_experts is not None
            and layer_id >= config.first_k_dense_replace
            and layer_id % config.moe_layer_freq == 0
        ):
            self.mlp = DeepseekV3MoE(f"{prefix}.mlp", config, weights)
        else:
            self.mlp = DeepseekV3MLP(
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
        rms_buffer,
        mlp_buffer,
        gathered_experts_out_buf: torch.Tensor,
        shared_expert_out_buf: torch.Tensor,
        default_device,
        default_dtype
    ):
        res = self.input_layernorm_soph(rms_buffer, hidden_states, residual)

        # Self Attention
        #t = Timer('attention')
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
        #t.end()

        # post attention rms norm
        attn_res = self.post_attention_layernorm_soph(
            rms_buffer, attn_output, res
        )

        #t.start('MLP')
        mlp_output = self.mlp(
            rms_buffer, mlp_buffer,
            gathered_experts_out_buf,
            shared_expert_out_buf,
            default_device,
            default_dtype)
        #t.end()

        return mlp_output, attn_res

class SophTensorEmbedding(nn.Module):
    def __init__(self, prefix: str, weights):
        super().__init__()
        self.weight = weights.get_tensor(f"{prefix}.weight")

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        out = torch.nn.functional.embedding(input, self.weight)

        return out

class DeepseekV3Model(torch.nn.Module):
    def __init__(self, prefix: str, config, weights: Weights):
        super().__init__()

        self.embed_tokens = SophTensorEmbedding(
            prefix=f"{prefix}.embed_tokens", weights=weights
        )

        self.layers = nn.ModuleList(
            [
                DeepseekV3Layer(
                    prefix,
                    layer_id,
                    config,
                    weights,
                )
                for layer_id in range(config.num_hidden_layers)
                # for layer_id in range(3, 5)
            ]
        )
        self.norm_soph = SophLlamaRMSNorm(prefix=f"{prefix}.norm", weights=weights, eps=config.rms_norm_eps)

        self.head_size = self.layers[0].self_attn.head_size
        self.value_head_size = self.layers[0].self_attn.value_head_size
        self.num_heads = self.layers[0].self_attn.num_heads
        self.num_key_value_heads = self.layers[0].self_attn.num_key_value_heads
        self.num_experts_per_tok = config.num_experts_per_tok
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim

        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.rotary_emb = PositionRotaryEmbedding.static(
            config=config,
            dim=self.qk_rope_head_dim,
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
            self.rms_buffer = torch.empty_like(hidden_states)
            self.attn_buffer = {}
            seqlen = hidden_states.shape[0]
            self.attn_buffer["padded_attn_out"] = hidden_states.new_empty((seqlen, self.num_heads, self.head_size))
            self.attn_buffer["attn_out"] = hidden_states.new_empty((seqlen, self.num_heads, self.value_head_size))
            self.attn_buffer["o_proj_out"] = torch.empty_like(hidden_states)
            # {lquery, normed_lquery, query, key, lkv_nope, normed_lkv_nope, key_nope, key_pe, value, paded_value}
            self.attn_buffer["lquery"] = hidden_states.new_empty((seqlen, self.q_lora_rank))
            self.attn_buffer["normed_lquery"] = hidden_states.new_empty((seqlen, self.q_lora_rank))
            self.attn_buffer["query"] = hidden_states.new_empty((seqlen, self.num_heads * self.head_size))
            self.attn_buffer["key"] = hidden_states.new_empty((seqlen, self.num_heads, self.head_size))
            self.attn_buffer["lkv_nope"] = hidden_states.new_empty((seqlen, self.kv_lora_rank))
            self.attn_buffer["normed_lkv_nope"] = hidden_states.new_empty((seqlen, self.kv_lora_rank))
            self.attn_buffer["key_pe"] = hidden_states.new_empty((seqlen, self.num_heads * self.qk_rope_head_dim))
            self.attn_buffer["key_nope"] = hidden_states.new_empty((seqlen, self.num_heads * self.qk_nope_head_dim))
            self.attn_buffer["lkv"] = hidden_states.new_empty((seqlen, self.kv_lora_rank + self.qk_rope_head_dim))
            self.attn_buffer["key_pe_nontile"] = hidden_states.new_empty((seqlen, self.qk_rope_head_dim))
            self.attn_buffer["value"] = hidden_states.new_empty((seqlen, self.num_heads * self.value_head_size))
            self.attn_buffer["padded_value"] = torch.zeros(seqlen, self.num_heads, self.head_size, device=default_device).to(default_dtype)

            self.mlp_buffer = torch.empty_like(hidden_states)
            self.gathered_experts_out_buf = torch.empty(
                hidden_states.size(0),
                self.num_experts_per_tok,
                hidden_states.size(1),
                device=default_device, dtype=default_dtype)
            self.shared_expert_out_buf =torch.empty_like(hidden_states)

        mlp_buffer = self.mlp_buffer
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
                rms_buffer,
                mlp_buffer,
                self.gathered_experts_out_buf,
                self.shared_expert_out_buf,
                default_device,
                default_dtype
            )

        self.norm_soph(rms_buffer, hidden_states, residual)

        return rms_buffer


class FlashDeepseekV3ForCausalLM(torch.nn.Module):
    def __init__(self, prefix: str, config, weights: Weights):
        super().__init__()

        self.model = DeepseekV3Model(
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
        input_lengths = seqlen.all_input_lengths if isinstance(seqlen, Seqlen) else seqlen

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
