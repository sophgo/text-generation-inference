# coding=utf-8

from contextlib import contextmanager
from typing import Optional, List, Tuple

import torch
import torch.distributed

from torch import nn
from torch.nn import functional as F
from transformers.activations import ACT2FN

from loguru import logger
import os
import time
import soph_config
import torch_tpu
import psutil
import numpy as np

from text_generation_server.layers.gptq import (
    GPTQWeightsLoader, GPTQWeight
)
from text_generation_server.utils.weights import (
    UnquantizedWeight,
    Weights,
)
from text_generation_server.layers.fp8 import HybridFP8UnquantLoader
from transformers.configuration_utils import PretrainedConfig
from text_generation_server.layers.attention.common import (
    Seqlen
)
from text_generation_server.layers.rotary import PositionRotaryEmbedding
from text_generation_server.layers import (
    TensorParallelRowLinear,
    TensorParallelColumnLinear,
    TensorParallelEmbedding,
    SpeculativeHead,
    TensorParallelMultiAdapterLinear,
    get_linear,
)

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
    elif config.model_type == "qwen2_moe":
        prefixes = ["q_proj", "k_proj", "v_proj"]
        sizes = [
            head_size * config.num_attention_heads,
            head_size * config.num_key_value_heads,
            head_size * config.num_key_value_heads,
        ]
        weight = torch.cat(
            [weights.get_sharded(f"{prefix}.{p}.weight", dim=0, to_dtype=False) for p in prefixes], dim=0
        )
        b = [weights.get_sharded(f"{prefix}.{p}.bias", dim=0) for p in prefixes]
        bias = torch.cat(b, dim=0)
        base_layer = TensorParallelColumnLinear(get_linear(weight, bias))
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
        qweight = weights.get_sharded(f"{prefix}.o_proj.qweight", dim=0, to_dtype=False)
        qzeros = weights.get_tensor(f"{prefix}.o_proj.qzeros", to_dtype=False)
        scales = weights.get_tensor(f"{prefix}.o_proj.scales", to_dtype=False)

        if bias and weights.process_group.rank() == 0:
            bias = weights.get_tensor(f"{prefix}.bias", to_dtype=False)
        else:
            bias = None
        weight = GPTQWeight(
            qweight=qweight,
            qzeros=qzeros,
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

class Qwen2moeGating(nn.Module):
    def __init__(self, prefix, weights, eps=1e-6):
        super().__init__()
        weight = weights.get_tensor(f"{prefix}.weight")
        self.weight = nn.Parameter(weight)
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        logits = torch.nn.functional.linear(hidden_states, self.weight)
        return logits

class FlashQwen2moeAttention(torch.nn.Module):
    def __init__(
        self,
        index: int,
        prefix: str,
        config,
        weights,
        dequant_weights = None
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
        if config.quantize:
            self.query_key_value_dequant = load_attention(config, prefix, dequant_weights, index)
            self.o_proj_dequant = load_oproj(config, prefix, dequant_weights, index)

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
        attn_output,
        layer_idx,
    ):
        if self.quantized and cu_seqlen_prefill is not None:
            qkv = self.query_key_value_dequant(hidden_states, adapter_data)
        elif self.quantized:
            qkv = self.query_key_value(hidden_states, adapter_data, output=attn_output[0])
        else:
            qkv = self.query_key_value(hidden_states, adapter_data)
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
        if self.quantized and cu_seqlen_prefill is not None:
            out = self.o_proj_dequant(attn_output[1].view(-1, self.num_heads * self.head_size))
        elif self.quantized:
            out = self.o_proj(attn_output[1].view(-1, self.num_heads * self.head_size), output=attn_output[2])
        else:
            out = self.o_proj(attn_output[1].view(-1, self.num_heads * self.head_size))
        return out

class SophQwen2moeMLP(nn.Module):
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
            torch.ops.my_ops.llama_mlp_forward(x, self.up_weight, self.gate_weight, self.down_weight, None, None, None, None, None, None, output, False)
        if self.process_group.size() > 1:
            torch.distributed.all_reduce(output, group=self.process_group)
        return output

class Qwen2moeSparseMoeBlock(nn.Module):
    def __init__(self, prefix, config, weights):
        super().__init__()
        process_group = weights.process_group
        self.config = config
        self.tp_rank = process_group.rank()
        self.tp_world_size = process_group.size()
        self.n_routed_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        if self.tp_world_size > self.n_routed_experts:
            raise ValueError(
                f"Tensor parallel size {self.tp_world_size} is greater than "
                f"the number of experts {self.n_routed_experts}.")

        # gating
        self.gate = Qwen2moeGating(prefix=f"{prefix}.mlp.gate",
                                   weights=weights,
                                   eps=config.rms_norm_eps)
        # expert
        self.experts = nn.ModuleList([
            SophQwen2moeMLP(
                prefix=f"{prefix}.mlp.experts.{idx}",
                config=config,
                weights=weights,
            )
            for idx in range(self.n_routed_experts)
        ])
        # shared expert
        if config.shared_expert_intermediate_size > 0:
            self.shared_expert = SophQwen2moeMLP(
                prefix=f"{prefix}.mlp.shared_expert",
                config=config,
                weights=weights,
            )
        else:
            self.shared_expert = None
        # shared_expert_gate
        self.shared_expert_gate = Qwen2moeGating(prefix=f"{prefix}.mlp.shared_expert_gate",
                                   weights=weights,
                                   eps=config.rms_norm_eps)

    def forward(self, hidden_states: torch.Tensor,
                final_hidden_states: torch.Tensor,
                cu_seqlen_prefill,
                experts_hidden_states,
                expert_output,
                shared_expert_output,
                default_device,
                default_dtype) -> torch.Tensor:
        router_logits = self.gate(hidden_states)
        router_logits = router_logits.to('cpu')
        # TPU computes asynchronously with CPU
        shared_expert_output = self.shared_expert(hidden_states, shared_expert_output, cu_seqlen_prefill)
        shared_weights = self.shared_expert_gate(hidden_states)
        sigmoid_shared_weights = F.sigmoid(shared_weights)
        weighted_shared_expert_output = sigmoid_shared_weights * shared_expert_output

        routing_weights = F.softmax(router_logits, dim=1, dtype=default_dtype)
        routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
        if self.norm_topk_prob:
            routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
        expert_mask = torch.nn.functional.one_hot(selected_experts, num_classes=self.n_routed_experts).permute(2, 1, 0)

        routing_weights_tpu = routing_weights.to(default_device, non_blocking=True)
        del shared_expert_output, shared_weights, sigmoid_shared_weights
        for expert_idx in range(self.n_routed_experts):
            idx, top_x = torch.where(expert_mask[expert_idx])
            if expert_idx == 0:
                torch_tpu.tpu.synchronize()
            if top_x.size(0):
                expert_layer = self.experts[expert_idx]
                top_x_numpy = top_x.numpy()
                idx_numpy = idx.numpy()
                num = top_x.shape[0]
                current_state = hidden_states[top_x_numpy] if np.any(top_x_numpy) else hidden_states[:1]
                current_hidden_states = expert_layer(current_state, expert_output[0:num,:], cu_seqlen_prefill)
                for i, topx_value in enumerate(top_x_numpy):
                    experts_hidden_states[top_x_numpy[i], :, idx_numpy[i]] = current_hidden_states[i, :]
        torch.bmm(experts_hidden_states, routing_weights_tpu.unsqueeze(2), out=final_hidden_states.unsqueeze(2))
        final_hidden_states +=  weighted_shared_expert_output
        return final_hidden_states

class Qwen2moeLayer(nn.Module):
    def __init__(self, index, prefix, config, weights, dequant_weights=None):
        super().__init__()
        logger.info(f'Init model layers {index}...')
        self.self_attn = FlashQwen2moeAttention(
            index=index,
            prefix=f"{prefix}.self_attn",
            config=config,
            weights=weights,
            dequant_weights=dequant_weights
        )

        if (config.num_experts is not None
                and (index + 1) % config.decoder_sparse_step == 0):
            self.mlp = Qwen2moeSparseMoeBlock(
                prefix,
                config,
                weights,
            )
        else:
            self.mlp = SophQwen2moeMLP(
                prefix=f"{prefix}.mlp",
                config=config,
                weights=weights,
            )

        self.input_layernorm = SophLlamaRMSNorm(
            prefix=f"{prefix}.input_layernorm", weights=weights, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = SophLlamaRMSNorm(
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
        rms_buffer,
        experts_hidden_states,
        expert_output,
        shared_expert_output,
        default_device,
        default_dtype,
        layer_idx,
    ):
        res = self.input_layernorm(rms_buffer, hidden_states, residual)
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
            attn_buffer,
            layer_idx,
        )
        attn_res = self.post_attention_layernorm(
            rms_buffer, attn_output, res
        )
        mlp_output = self.mlp(rms_buffer, mlp_buffer, cu_seqlen_prefill,
                 experts_hidden_states, expert_output, shared_expert_output,
                 default_device, default_dtype)
        return mlp_output, attn_res

class SophTensorEmbedding(nn.Module):
    def __init__(self, prefix: str, weights):
        super().__init__()
        self.weight = weights.get_tensor(f"{prefix}.weight")

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        out = torch.nn.functional.embedding(input, self.weight)
        return out

class Qwen2moeModel(torch.nn.Module):
    def __init__(self, prefix, config, weights, dequant_weights=None):
        super().__init__()

        self.num_experts_per_tok = config.num_experts_per_tok
        process_group = weights.process_group
        self.tp_rank = process_group.rank()
        self.tp_world_size = process_group.size()
        self.layers = nn.ModuleList()
        with no_fp8(weights):
            self.layers.append(
                Qwen2moeLayer(
                    index=0,
                    prefix=(
                        "model.layers.0" if not prefix else "{prefix}.model.layers.0"
                    ),
                    config=config,
                    weights=weights,
                    dequant_weights=dequant_weights
                )
            )

        self.layers.extend(
            [
                Qwen2moeLayer(
                    index=layer_id,
                    prefix=(
                        f"model.layers.{layer_id}"
                        if not prefix
                        else f"{prefix}.model.layers.{layer_id}"
                    ),
                    config=config,
                    weights=weights,
                    dequant_weights=dequant_weights
                )
                # Skip first and last layers
                for layer_id in range(1, config.num_hidden_layers - 1)
            ]
        )

        if config.num_hidden_layers > 1:
            with no_fp8(weights):
                last_layer_id = config.num_hidden_layers - 1
                self.layers.append(
                    Qwen2moeLayer(
                        index=last_layer_id,
                        prefix=(
                            f"model.layers.{last_layer_id}"
                            if not prefix
                            else f"{prefix}.model.layers.{last_layer_id}"
                        ),
                        config=config,
                        weights=weights,
                        dequant_weights=dequant_weights
                    )
                )

        self.norm = SophLlamaRMSNorm(
            prefix="model.norm", weights=weights, eps=config.rms_norm_eps
        )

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
        adapter_data,
    ) -> torch.Tensor:
        # init some value may be used later
        default_device = inputs_embeds.device
        default_dtype = inputs_embeds.dtype
        residual = None
        # init tensor used in Qwen2moeSparseMoeBlock
        experts_hidden_states = torch.zeros(inputs_embeds.size(0), inputs_embeds.size(1), self.num_experts_per_tok).to(default_dtype).to(default_device)
        expert_output = torch.zeros(inputs_embeds.size(0), inputs_embeds.size(1)).to(default_dtype).to(default_device)
        shared_expert_output = torch.empty_like(inputs_embeds)
        mlp_buffer = torch.zeros(inputs_embeds.size(0), inputs_embeds.size(1)).to(default_device).to(default_dtype)
        attn_buffer = []
        attn_buffer.append(inputs_embeds.new_empty(inputs_embeds.shape[0], (self.num_heads + 2 * self.num_key_value_heads) * self.head_size))
        attn_buffer.append(inputs_embeds.new_empty((inputs_embeds.shape[0], self.num_heads, self.head_size)))
        attn_buffer.append(torch.empty_like(inputs_embeds))
        rms_buffer = torch.empty_like(inputs_embeds)
        hidden_states = inputs_embeds

        cos, sin = self.rotary_emb.get_cos_sin(
            position_ids, max_s, default_dtype
        )
        cos = cos.repeat(1, 1, 2).to(default_device)
        sin = sin.repeat(1, 1, 2).to(default_device)
        mask = None     # do not generate mask, cause llama_attention generate mask in kernel
        # if cu_seqlen_prefill is not None:
        #     mask = torch.triu(torch.full((max_s, max_s), float('-65504.0'), dtype=default_dtype), diagonal=1).to(default_device)
        for i, layer in enumerate(self.layers):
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
                experts_hidden_states,
                expert_output,
                shared_expert_output,
                default_device,
                default_dtype,
                i,
            )
        self.norm(rms_buffer, hidden_states, residual)
        return rms_buffer

class Qwen2moeForCausalLM(torch.nn.Module):
    def __init__(self, prefix: str, config, weights):
        super().__init__()

        dequant_weights = None
        if config.quantize:
            from text_generation_server.utils.quantization import get_loader
            from text_generation_server.utils import (
                weight_files,
                Weights,
            )
            from text_generation_server.models.globals import (DEQUANT_ID)
            dequant_weights_loader = get_loader(None, DEQUANT_ID, None)
            dequant_files = weight_files(DEQUANT_ID, revision=None, extension=".safetensors")
            dequant_weights = Weights(
                dequant_files,
                weights.device,
                torch.float16,
                process_group=weights.process_group,
                aliases=weights.aliases,
                weights_loader=dequant_weights_loader,
            )
        with no_fp8(weights):
            self.embed_tokens = SophTensorEmbedding(
                prefix="model.embed_tokens", weights=weights
            )
        self.model = Qwen2moeModel(prefix, config, weights, dequant_weights)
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

        self.max_past = config.sliding_window
        self.max_past_tensor = (
            torch.tensor(config.sliding_window, device=weights.device)
            if self.max_past is not None
            else None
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
    ) -> torch.Tensor:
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
            adapter_data=adapter_data,
        )
        if lm_head_indices is not None:
            hidden_states = hidden_states[lm_head_indices]
        logits, speculative_logits = self.lm_head(hidden_states)
        return logits, speculative_logits
