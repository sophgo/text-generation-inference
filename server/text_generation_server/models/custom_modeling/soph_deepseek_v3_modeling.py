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
from text_generation_server.utils.speculate import get_speculate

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
        num_nextn_predict_layers=1,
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
        self.num_nextn_predict_layers = num_nextn_predict_layers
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


class Indexer(torch.nn.Module):
    def __init__(self, prefix, config, weights):
        super().__init__()
        self.process_group = weights.process_group
        self.hidden_size = config.hidden_size
        self.q_lora_rank = config.q_lora_rank
        self.rope_head_dim = config.qk_rope_head_dim
        self.num_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.topk = config.index_topk
        self.softmax_scale = self.head_dim**-0.5

        self.k_norm = torch.nn.LayerNorm.load(
            f"{prefix}.k_norm", weights, eps=1e-6
        )
        self.rotary_emb = PositionRotaryEmbedding.static(
            config=config,
            dim=self.rope_head_dim,
            base=config.rope_theta,
            device=weights.device,
        )

        # load weight block size
        self.weight_block_size = config.quantization_config["weight_block_size"]
        assert self.weight_block_size[0] == self.weight_block_size[1]
        self.weight_block_size = self.weight_block_size[0]

        # load wq_b, wk, weights_proj
        self.wq_b = get_linear_weight(weights, f"{prefix}.wq_b")
        self.wk = get_linear_weight(weights, f"{prefix}.wk")
        self.weights_proj = weights.get_tensor(f"{prefix}.weights_proj.weight")

        # ---buffer--
        self.max_seq_len = 0
        self.max_cache_size = 18432
        self.k_cache = None


    def forward(
        self,
        hidden_states,
        cos,
        sin,
        qr,
        cu_seqlen_prefill,
        input_lengths,
        cache_lengths,
        indexer_buffer
    ):
        batch = input_lengths.shape[0]
        seqlen = qr.shape[0]
        if self.k_cache is None:
            self.k_cache = torch.empty((batch, self.max_cache_size, self.head_dim), device=hidden_states.device, dtype=hidden_states.dtype)

        q = indexer_buffer["q"]
        k_cur = indexer_buffer["k"]
        w = indexer_buffer["w"]
        q_pe = indexer_buffer["q_pe"]
        k_pe = indexer_buffer["k_pe"]
        topk_indices = indexer_buffer["topk_indices"]

        # project q & k
        torch.ops.my_ops.mm_w8a16_dq_forward(qr, *self.wq_b, q, self.weight_block_size)
        q = q.view(-1, self.num_heads, self.head_dim)
        q_pe.copy_(q[..., :self.rope_head_dim])

        torch.ops.my_ops.mm_w8a16_dq_forward(hidden_states, *self.wk, k_cur, self.weight_block_size)
        k_n = self.k_norm(k_cur)
        k_pe.copy_(k_n[..., :self.rope_head_dim])

        # RoPE
        q_pe, k_pe = apply_rotary_pos_emb(q_pe, k_pe.unsqueeze(1), cos, sin)
        q[..., :self.rope_head_dim].copy_(q_pe)
        k_cur[..., :self.rope_head_dim].copy_(k_pe.squeeze(1))

        # Hdt
        torch.ops.my_ops.Hdt_forward(q, q, self.softmax_scale)
        torch.ops.my_ops.Hdt_forward(k_cur, k_cur, self.softmax_scale)

        # w = x * weights_proj
        torch.matmul(hidden_states, self.weights_proj.T, out=w)
        w.mul_(self.num_heads ** -0.5)
        w.mul_(self.softmax_scale) #(S, H)

        # compute topk indices for each batch
        torch.ops.my_ops.fused_topk_indices(
            topk_indices,
            q,
            k_cur,
            w,
            self.k_cache,
            input_lengths,
            cache_lengths,
            self.topk,
            self.num_heads,
            self.head_dim,
            self.max_cache_size,
            self.softmax_scale,
            0 if cu_seqlen_prefill is not None else 1
        )

        return topk_indices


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

        self.weight_block_size = config.quantization_config["weight_block_size"]
        assert self.weight_block_size[0] == self.weight_block_size[1]
        self.weight_block_size = self.weight_block_size[0]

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

            # load q-b fp8 weights and f16 scales, with parallel
            assert config.attention_bias is False
            self.q_b_weight = weights.get_weights_col(f"{prefix}.q_b_proj")

        self.kv_scales = get_kv_scales(weights, f"{prefix}")

        self.kv_a_layernorm = SophLlamaRMSNorm(
            prefix=f"{prefix}.kv_a_layernorm", weights=weights, eps=config.rms_norm_eps
        )

        # load kv-a fp8 weights and f16 scales, no parallel
        self.kv_a_weight_with_mqa = get_linear_weight(weights, f"{prefix}.kv_a_proj_with_mqa")
        # load kv-b fp8 weights and f16 scales, with parallel
        self.kv_b_weight = weights.get_weights_col(f"{prefix}.kv_b_proj")

        self.o_proj_weight = weights.get_weights_row(prefix=f"{prefix}.o_proj")
        self.num_groups = self.num_heads // self.num_key_value_heads
        self.quantized = config.quantize

        # register kv-cache buffer and pe-cache buffer, {batch, seqlen, kv_lora_rank}
        if os.getenv('chat_token_num') is None:
            self.max_cache_size = 2048
        else:
            self.max_cache_size = soph_config.CONTEXT_LEN + soph_config.DECODE_TOKEN_LEN + int(os.getenv("chat_token_num", "0"))

        self.indexer = None
        if config.architectures[0] == 'DeepseekV32ForCausalLM':
            self.indexer = Indexer(f"{prefix}.indexer", config=config, weights=weights)
        self.kv_cache = None
        self.pe_cache = None
        self.use_paged_kv_cache = True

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
        cache_lengths,
        kvu,
        max_s: int,
        mask,
        attention_output,
        indexer_buffer
    ):
        batch = input_lengths.shape[0]
        if self.kv_cache is None and self.use_paged_kv_cache == False:
            self.kv_cache = torch.empty(batch, self.max_cache_size, self.kv_lora_rank,
                                        device=hidden_states.device, dtype=hidden_states.dtype)
            self.pe_cache = torch.empty(batch, self.max_cache_size, self.qk_rope_head_dim,
                                        device=hidden_states.device, dtype=hidden_states.dtype)
        seqlen = hidden_states.shape[0]
        lquery = attention_output["lquery"]
        normed_lquery = attention_output["normed_lquery"]
        lkv = attention_output["lkv"]
        normed_lkv_nope = attention_output["normed_lkv_nope"]

        lkv_nope = attention_output["lkv_nope"]
        normed_lkv_nope = attention_output["normed_lkv_nope"]
        key_pe = attention_output["key_pe"]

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

        is_prefill = cu_seqlen_prefill is not None
        generate_token = 1 if is_prefill else input_lengths[0]

        topk_indices = None
        if self.indexer is not None:
            topk_indices = self.indexer(
                hidden_states,
                cos,
                sin,
                query,
                cu_seqlen_prefill,
                input_lengths,
                cache_lengths,
                indexer_buffer
            )

        if self.use_paged_kv_cache == False:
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
                kvu,
                mask,
                input_lengths,
                self.num_heads,
                generate_token,
                self.q_lora_rank,
                self.kv_lora_rank,
                self.qk_nope_head_dim,
                self.qk_rope_head_dim,
                self.value_head_size,
                max_s,
                self.weight_block_size,
                self.kv_cache.shape[1],
                self.softmax_scale,
                0 if is_prefill else 1)
        elif self.indexer is None:
            torch.ops.my_ops.paged_latent_attention_fp8(
                attention_output["attn_out"],
                query,
                normed_lkv_nope,
                key_pe,
                self.q_b_weight.weight,
                self.kv_b_weight.weight,
                kv_cache.key,
                kv_cache.value,
                cos,
                sin,
                self.q_b_weight.weight_scale,
                self.kv_b_weight.weight_scale,
                block_tables,
                slots if cu_seqlen_prefill is None else block_tables,
                kvu,
                mask,
                input_lengths,
                cache_lengths,
                self.num_heads,
		        generate_token,
                self.q_lora_rank,
                self.kv_lora_rank,
                self.qk_nope_head_dim,
                self.qk_rope_head_dim,
                self.value_head_size,
                max_s,
                self.weight_block_size,
                block_tables.shape[1],
                kv_cache.key.shape[1],
                self.softmax_scale,
                2 if is_prefill else 3)
        else:
            torch.ops.my_ops.paged_sparse_attention_fp8(
                attention_output["attn_out"],
                query,
                normed_lkv_nope,
                key_pe,
                self.q_b_weight.weight,
                self.kv_b_weight.weight,
                kv_cache.key,
                kv_cache.value,
                cos,
                sin,
                self.q_b_weight.weight_scale,
                self.kv_b_weight.weight_scale,
                block_tables,
                slots if cu_seqlen_prefill is None else block_tables,
                kvu,
                mask,
                input_lengths,
                cache_lengths,
                topk_indices,
                # indexer_buffer["indices_mask_buffer"],
                self.num_heads,
		        generate_token,
                self.q_lora_rank,
                self.kv_lora_rank,
                self.qk_nope_head_dim,
                self.qk_rope_head_dim,
                self.value_head_size,
                max_s,
                self.weight_block_size,
                block_tables.shape[1],
                kv_cache.key.shape[1],
                topk_indices.shape[1],
                self.softmax_scale,
                2 if is_prefill else 3)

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

g_routed_experts = None

class DeepseekV3MoE(nn.Module):
    def __init__(
        self,
        prefix,
        config: DeepseekV3Config,
        weights,
    ):
        super().__init__()

        self.hidden_dim = config.hidden_size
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

    def get_fixed_experts(self, seq_len):
        global g_routed_experts
        if g_routed_experts is not None:
            return g_routed_experts

        activated_expert_num = 192

        # 1. randomly select activated_expert_num expert indices from range(0, 256)
        activated_experts = torch.randperm(self.n_routed_experts)[:activated_expert_num]

        # 2. for each token, randomly select top_k (aka num_experts_per_tok) from these indices
        # sample indices into activated_experts
        rand_idx = torch.randint(
            low=0,
            high=activated_expert_num,
            size=(seq_len, self.top_k)
        )

        routed_experts = activated_experts[rand_idx].to(torch.int32)

        g_routed_experts = routed_experts.to(self.gate_weights.device)
        return g_routed_experts

    def update_buffer(self, seqlen, device, force_update=False):
        if not force_update and seqlen <= self.max_seq_len:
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
        selected_experts_middle: torch.Tensor,
        routing_weights_middle: torch.Tensor,
        gather_buffer: torch.Tensor,
        scatter_buffer: torch.Tensor,
        is_graph_mode,
        default_device,
        default_dtype):

        seq_len, h = x.shape
        self.update_buffer(seq_len, x.device, is_graph_mode)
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
        num_select_experts = None

        #if seq_len <= 128:
        #    selected_experts = self.get_fixed_experts(seq_len)

        block_size = 128
        num_experts = self.n_routed_experts
        num_experts_per_tok = self.top_k
        use_grouped_topk = True
        num_expert_group = self.n_group
        topk_group = self.topk_group
        torch.ops.my_ops.fused_moe_fused_experts_v2(gathered_experts_out_buf, x,
                                                output_sample, input_sample,
                                                self.gate_weights, self.up_weights, self.down_weights,
                                                self.gate_scales, self.up_scales, self.down_scales,
                                                selected_experts, routing_weights,
                                                num_select_experts,
                                                selected_experts_middle, routing_weights_middle,
                                                gather_buffer, scatter_buffer,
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

        return out

class DeepseekV3Layer(nn.Module):
    def __init__(self, prefix, layer_id, config, weights):
        super().__init__()
        if soph_config.DEBUG_MODE:
            self.mtp_start_layer_idx = 61
        self.mtp_start_layer_idx = config.num_hidden_layers
        self.num_mtp_layers = config.num_nextn_predict_layers # num_nextn_predict_layers=1 for deepseek_v3 mtp
        if layer_id not in range(self.mtp_start_layer_idx, self.mtp_start_layer_idx + self.num_mtp_layers):
            logger.info(f'Init main model layers {layer_id}...')
        else:
            logger.info(f'Init mtp model layers {layer_id}...')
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

        self.process_group = weights.process_group
        # some options about weight (such as contiguous) will induce significant memory consumption
        # the cached weight(memory mapping) in RAM can be freed by relasing file handles.
        # This will not result in additional time cost in weight loading
        weights._handles.clear()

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
        cache_lengths,
        kvu,
        max_s: int,
        mask,
        attn_buffer,
        rms_buffer,
        mlp_buffer,
        indexer_buffer,
        gathered_experts_out_buf: torch.Tensor,
        shared_expert_out_buf: torch.Tensor,
        selected_experts_middle: torch.Tensor,
        routing_weights_middle: torch.Tensor,
        gather_buffer: torch.Tensor,
        scatter_buffer: torch.Tensor,
        is_graph_mode,
        default_device,
        default_dtype,
        **kwargs,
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
            cache_lengths,
            kvu,
            max_s,
            mask,
            attn_buffer,
            indexer_buffer
        )
        #t.end()
        is_prefill = cu_seqlen_prefill is not None
        # post attention rms norm
        attn_res = self.post_attention_layernorm_soph(
            rms_buffer, attn_output, res
        )

        #t.start('MLP')
        mlp_output = self.mlp(
            rms_buffer, mlp_buffer,
            gathered_experts_out_buf,
            shared_expert_out_buf,
            selected_experts_middle,
            routing_weights_middle,
            gather_buffer,
            scatter_buffer,
            is_graph_mode,
            default_device,
            default_dtype)
        #t.end()
        # Reduce sum
        if self.process_group.size() > 1:
            torch.distributed.all_reduce(mlp_output, group=self.process_group)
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
        self.n_routed_experts = config.n_routed_experts
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim

        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.index_n_heads = None
        self.index_head_dim = None
        self.index_topk = None
        if config.architectures[0] == 'DeepseekV32ForCausalLM':
            self.index_n_heads = config.index_n_heads
            self.index_head_dim = config.index_head_dim
            self.index_topk = config.index_topk
        self.rotary_emb = PositionRotaryEmbedding.static(
            config=config,
            dim=self.qk_rope_head_dim,
            base=config.rope_theta,
            device=weights.device,
        )

        self.mlp_buffer  = None
        self.attn_buffer = None
        self.rms_buffer  = None
        self.indexer_buffer = None
        self.gathered_experts_out_buf = None
        self.gathered_experts_out_capacity = 0

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seqlen_prefill: Optional[torch.Tensor],
        kv_cache: List[Tuple[torch.Tensor, torch.Tensor]],
        block_tables: torch.Tensor,
        slots: torch.Tensor,
        input_lengths: torch.Tensor,
        cache_lengths: torch.Tensor,
        max_s: int,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        default_device = hidden_states.device
        default_dtype = hidden_states.dtype
        seqlen = hidden_states.shape[0]
        residual = None
        is_graph_mode = input_lengths.device.type != 'cpu'
        if is_graph_mode or self.mlp_buffer is None or hidden_states.shape[0] != self.mlp_buffer.shape[0]:
            self.rms_buffer = torch.empty_like(hidden_states)
            self.attn_buffer = {}
            # logger.info(f"seqlen: {seqlen}, hidden_states.shape: {hidden_states.shape}")
            self.attn_buffer["attn_out"] = hidden_states.new_empty((seqlen, self.num_heads, self.value_head_size))
            self.attn_buffer["o_proj_out"] = torch.empty_like(hidden_states)
            self.attn_buffer["lquery"] = hidden_states.new_empty((seqlen, self.q_lora_rank))
            self.attn_buffer["normed_lquery"] = hidden_states.new_empty((seqlen, self.q_lora_rank))
            self.attn_buffer["lkv_nope"] = hidden_states.new_empty((seqlen, self.kv_lora_rank))
            self.attn_buffer["normed_lkv_nope"] = hidden_states.new_empty((seqlen, self.kv_lora_rank))
            self.attn_buffer["lkv"] = hidden_states.new_empty((seqlen, self.kv_lora_rank + self.qk_rope_head_dim))
            self.attn_buffer["key_pe"] = hidden_states.new_empty((seqlen, self.qk_rope_head_dim))

            if self.index_head_dim is not None:
                self.indexer_buffer = {}
                self.indexer_buffer["q"] = hidden_states.new_empty((seqlen, self.index_n_heads*self.index_head_dim))
                self.indexer_buffer["k"] = hidden_states.new_empty((seqlen, self.index_head_dim))
                self.indexer_buffer["w"] = hidden_states.new_empty((seqlen, self.index_n_heads))
                self.indexer_buffer["q_pe"] = hidden_states.new_empty((seqlen, self.index_n_heads, self.qk_rope_head_dim))
                self.indexer_buffer["k_pe"] = hidden_states.new_empty((seqlen, self.qk_rope_head_dim))
                self.indexer_buffer["topk_indices"] = torch.full((seqlen, self.index_topk), -1, dtype=torch.int32, device=hidden_states.device)
                self.indexer_buffer["indices_mask_buffer"] = hidden_states.new_empty((max_s, max_s), dtype=torch.int32)

            self.mlp_buffer = torch.empty_like(hidden_states)
            self.shared_expert_out_buf =torch.empty_like(hidden_states)

        need_gathered_realloc = (
            self.gathered_experts_out_buf is None
            or seqlen > self.gathered_experts_out_capacity
            or self.gathered_experts_out_buf.device != default_device
            or self.gathered_experts_out_buf.dtype != default_dtype
            or self.gathered_experts_out_buf.shape[1] != self.num_experts_per_tok
            or self.gathered_experts_out_buf.shape[2] != hidden_states.size(1)
        )
        if need_gathered_realloc:
            new_capacity = max(1, self.gathered_experts_out_capacity)
            while new_capacity < seqlen:
                new_capacity *= 2
            self.gathered_experts_out_capacity = new_capacity
            self.gathered_experts_out_buf = torch.empty(
                new_capacity,
                self.num_experts_per_tok,
                hidden_states.size(1),
                device=default_device,
                dtype=default_dtype,
            )

            self.selected_experts_middle = torch.empty(self.n_routed_experts, hidden_states.shape[0], dtype = torch.int32, device=default_device)
            self.routing_weights_middle = torch.empty(self.n_routed_experts * 2, hidden_states.shape[0], dtype = torch.int32, device=default_device)
            self.gather_buffer = torch.empty(self.n_routed_experts, hidden_states.shape[0], dtype = torch.int32, device=default_device)
            self.scatter_buffer = torch.empty(self.n_routed_experts, hidden_states.shape[0], self.num_experts_per_tok, dtype = torch.int32, device=default_device)


        mlp_buffer = self.mlp_buffer
        rms_buffer = self.rms_buffer
        attn_buffer = self.attn_buffer
        indexer_buffer = self.indexer_buffer

        # Get rotary cos and sin for this forward
        # Avoid to index in each layer
        cos, sin = self.rotary_emb.get_cos_sin(
            position_ids, max_s, default_dtype
        )
        cos = cos.repeat(1, 1, 2).to(default_device)
        sin = sin.repeat(1, 1, 2).to(default_device)

        # kvu cache
        kvu = None
        if cu_seqlen_prefill is not None:
            kvu = torch.empty((max_s, self.num_heads, self.qk_nope_head_dim + self.value_head_size), dtype=default_dtype).to(default_device)

         # mask
        mask = None
        # TPU auto generate mask
        # if cu_seqlen_prefill is not None:
        #     mask = torch.triu(torch.full((max_s, max_s), -65504.0, dtype=default_dtype), diagonal=1).to(default_device)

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
                cache_lengths,
                kvu,
                max_s,
                mask,
                attn_buffer,
                rms_buffer,
                mlp_buffer,
                indexer_buffer,
                self.gathered_experts_out_buf[:seqlen],
                self.shared_expert_out_buf,
                self.selected_experts_middle,
                self.routing_weights_middle,
                self.gather_buffer,
                self.scatter_buffer,
                is_graph_mode,
                default_device,
                default_dtype,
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

        self.hybrid_mode_attention = True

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
        cache_lengths = seqlen.cache_lengths if isinstance(seqlen, Seqlen) else seqlen

        hidden_states = self.model(
            input_ids,
            position_ids,
            cu_seqlen_prefill,
            kv_cache,
            block_tables,
            slots,
            input_lengths,
            cache_lengths,
            max_s,
        )
        lm_head_input = hidden_states[lm_head_indices] if lm_head_indices is not None else hidden_states
        logits, speculative_logits = self.lm_head(lm_head_input)
        if get_speculate() > 0:
            return logits, hidden_states
        else:
            return logits, speculative_logits
