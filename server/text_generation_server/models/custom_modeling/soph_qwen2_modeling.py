import torch
import torch.distributed

from torch import nn
from transformers.activations import ACT2FN
from typing import Optional, List, Tuple

from text_generation_server.layers import (
    TensorParallelRowLinear,
    TensorParallelColumnLinear,
    SpeculativeHead,
)
from text_generation_server.layers.rotary import PositionRotaryEmbedding
from text_generation_server.layers.linear import get_linear
from text_generation_server.layers.attention.common import Seqlen
from text_generation_server.layers.gptq import (
    GPTQWeightsLoader,
    GPTQWeight
)

import os
import soph_config
import torch_tpu
from loguru import logger

def load_attention(config, prefix, weights):
    if config.num_attention_heads != config.num_key_value_heads:
        return _load_gqa(config, prefix, weights)
    else:
        return TensorParallelColumnLinear.load_multi(
            config,
            prefixes=[f"{prefix}.q_proj", f"{prefix}.k_proj", f"{prefix}.v_proj"],
            dim=0,
            weights=weights,
            bias=True,
        )

def _load_gqa(config, prefix: str, weights):
    assert config.hidden_size % config.num_attention_heads == 0
    assert config.num_attention_heads % weights.process_group.size() == 0

    if isinstance(weights.weights_loader, GPTQWeightsLoader):
        prefixes = [f"{prefix}.q_proj", f"{prefix}.k_proj", f"{prefix}.v_proj"]
        qweight = torch.cat(
            [weights.get_sharded(f"{p}.qweight", dim=0, to_dtype=False) for p in prefixes], dim=0
        )
        scales = torch.cat(
            [weights.get_sharded(f"{p}.scales", dim=0, to_dtype=False) for p in prefixes], dim=0
        )
        qzeros = torch.cat(
            [weights.get_sharded(f"{p}.qzeros", dim=0, to_dtype=False) for p in prefixes], dim=0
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
        b = [weights.get_sharded(f"{p}.bias", dim=0) for p in prefixes]
        bias = torch.cat(b, dim=0)
        return TensorParallelColumnLinear(get_linear(weight, bias))

    return TensorParallelColumnLinear.load_multi(
        config,
        prefixes=[f"{prefix}.q_proj", f"{prefix}.k_proj", f"{prefix}.v_proj"],
        dim=0,
        weights=weights,
        bias=True,
    )

def load_oproj(config, prefix: str, weights):
    if isinstance(weights.weights_loader, GPTQWeightsLoader):
        bias = getattr(config, "attention_bias", False)
        qweight = weights.get_sharded(f"{prefix}.o_proj.qweight", dim=1, to_dtype=False)
        qzeros = weights.get_sharded(f"{prefix}.o_proj.qzeros", dim=1, to_dtype=False)
        scales = weights.get_sharded(f"{prefix}.o_proj.scales", dim=1, to_dtype=False)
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

class Qwen2Attention(torch.nn.Module):
    def __init__(
        self,
        prefix: str,
        config,
        weights,
        dequant_weights = None
    ):
        super().__init__()
        self.max_past = (
            config.sliding_window if config.sliding_window is not None else -1
        )
        self.num_heads = config.num_attention_heads
        self.hidden_size = config.hidden_size
        self.head_size = self.hidden_size // self.num_heads

        self.softmax_scale = self.head_size**-0.5

        self.num_heads = self.num_heads // weights.process_group.size()
        self.num_key_value_heads = (
            config.num_key_value_heads // weights.process_group.size()
        )
        self.query_key_value = load_attention(config, prefix, weights)

        self.o_proj = load_oproj(config, prefix, weights)
        self.num_groups = self.num_heads // self.num_key_value_heads
        self.quantized = config.quantize
        if config.quantize:
            self.query_key_value_dequant = load_attention(config, prefix, dequant_weights)
            self.o_proj_dequant = load_oproj(config, prefix, dequant_weights)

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
        max_s,
        prefill_cache_indices,
        mask,
        attention_output,
    ):
        if self.quantized and cu_seqlen_prefill is not None:
            qkv = self.query_key_value_dequant(hidden_states, output=attention_output[0])
        elif self.quantized:
            qkv = self.query_key_value(hidden_states, output=attention_output[0])
        else:
            qkv = self.query_key_value(hidden_states)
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

        block_size = kv_cache[1].shape[1]
        if cu_seqlen_prefill is not None:
            # prefill
            save_slots = block_tables
            fetch_slots = None
            torch.ops.my_ops.llama_attention(attention_output[1], query, key, value, kv_cache[0], kv_cache[1],
                                              cos, sin, input_lengths, save_slots, fetch_slots, mask,
                                              block_tables.size(1), max_s, block_size, self.softmax_scale, 2)
        else :
            # decode
            save_slots = slots.unsqueeze(1)
            fetch_slots = block_tables
            torch.ops.my_ops.llama_attention(attention_output[1], query, key, value, kv_cache[0], kv_cache[1],
                                             cos, sin, input_lengths, save_slots, fetch_slots, mask,
                                             block_tables.size(1), max_s, block_size, self.softmax_scale, 3)

        if self.quantized and cu_seqlen_prefill is not None: #quantized prefill
            out = self.o_proj_dequant(attention_output[1].view(-1, self.num_heads * self.head_size), output=attention_output[2])
        elif self.quantized: #quantized decode
            out = self.o_proj(attention_output[1].view(-1, self.num_heads * self.head_size), output=attention_output[2])
        else: #normal
            out = self.o_proj(attention_output[1].view(-1, self.num_heads * self.head_size))
        return out


class SophQwen2MLP(nn.Module):
    def __init__(self, prefix, config, weights, dequant_weights=None):
        super().__init__()
        self.quantized = config.quantize
        if config.quantize:
            assert isinstance(weights.weights_loader, GPTQWeightsLoader)
            self.bits = weights.weights_loader.bits
            self.groupsize = weights.weights_loader.groupsize
            #prefill
            self.up_weight = dequant_weights.get_sharded(f"{prefix}.up_proj.weight", dim=1, to_dtype=False)
            self.gate_weight = dequant_weights.get_sharded(f"{prefix}.gate_proj.weight", dim=1, to_dtype=False)
            self.down_weight = dequant_weights.get_sharded(f"{prefix}.down_proj.weight", dim=0, to_dtype=False)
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
            self.up_weight = weights.get_sharded(f"{prefix}.up_proj.weight", dim=0, to_device=False).transpose(0,1).contiguous().to('tpu')
            self.gate_weight = weights.get_sharded(f"{prefix}.gate_proj.weight", dim=0, to_device=False).transpose(0,1).contiguous().to('tpu')
            self.down_weight = weights.get_sharded(f"{prefix}.down_proj.weight", dim=1, to_device=False).transpose(0,1).contiguous().to('tpu')
        self.process_group = weights.process_group

    def forward(self, x, output, cu_seqlen_prefill):
        if self.quantized and cu_seqlen_prefill is None:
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


class Qwen2Layer(nn.Module):
    def __init__(self, prefix, layer_id, config, weights, dequant_weights=None):
        super().__init__()
        logger.info(f'Init model layers {layer_id}...')
        prefix = f"{prefix}.layers.{layer_id}"
        self.layer_id = layer_id
        self.self_attn = Qwen2Attention(
            prefix=f"{prefix}.self_attn", config=config, weights=weights, dequant_weights=dequant_weights
        )
        self.mlp = SophQwen2MLP(prefix=f"{prefix}.mlp", config=config, weights=weights, dequant_weights=dequant_weights)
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
        max_s,
        prefill_cache_indices,
        mask,
        attn_buffer,
        mlp_buffer,
        rms_buffer
    ):
        res = self.input_layernorm_soph(rms_buffer, hidden_states, residual)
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
            prefill_cache_indices,
            mask,
            attn_buffer
        )
        attn_res = self.post_attention_layernorm_soph(
            rms_buffer, attn_output, res
        )
        self.mlp(rms_buffer, mlp_buffer, cu_seqlen_prefill)
        return mlp_buffer, attn_res

class SophTensorEmbedding(nn.Module):
    def __init__(self, prefix: str, weights):
        super().__init__()
        self.weight = weights.get_tensor(f"{prefix}.weight")

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        out = torch.nn.functional.embedding(input, self.weight)

        return out


class Qwen2Model(torch.nn.Module):
    def __init__(self, prefix: str, config, weights, dequant_weights=None):
        super().__init__()
        process_group = weights.process_group
        self.tp_rank = process_group.rank()
        self.tp_world_size = process_group.size()
        self.embed_tokens = SophTensorEmbedding(
            prefix=f"{prefix}.embed_tokens", weights=weights
        )
        self.layers = nn.ModuleList(
            [
                Qwen2Layer(
                    prefix,
                    layer_id,
                    config,
                    weights,
                    dequant_weights=dequant_weights
                )
                for layer_id in range(config.num_hidden_layers)
            ]
        )

        self.norm_soph = SophLlamaRMSNorm(prefix=f"{prefix}.norm", weights=weights, eps=config.rms_norm_eps)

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
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seqlen_prefill: Optional[torch.Tensor],
        kv_cache: List[Tuple[torch.Tensor, torch.Tensor]],
        block_tables: torch.Tensor,
        slots: torch.Tensor,
        input_lengths: torch.Tensor,
        max_s: int,
        true_max_s: int,
        prefill_cache_indices: Optional[torch.Tensor],
    ) -> torch.Tensor:
        # init some value may be used later
        hidden_states = self.embed_tokens(input_ids)
        default_device = hidden_states.device
        default_dtype = hidden_states.dtype
        residual = None
        if self.mlp_buffer is None or hidden_states.shape[0] != self.mlp_buffer.shape[0]:
            self.mlp_buffer = torch.empty_like(hidden_states)
        # {MM-QKV output, Attention output, Attention_FC output}
            self.attn_buffer = []
            self.attn_buffer.append(hidden_states.new_empty(hidden_states.shape[0], (self.num_heads + 2 * self.num_key_value_heads) * self.head_size))
            self.attn_buffer.append(hidden_states.new_empty((hidden_states.shape[0], self.num_heads, self.head_size)))
            self.attn_buffer.append(torch.empty_like(hidden_states))
            self.rms_buffer = torch.empty_like(hidden_states)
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
                block_tables,+
                slots,
                input_lengths,
                max_s,
                prefill_cache_indices,
                mask,
                attn_buffer,
                mlp_buffer,
                rms_buffer,
            )

        self.norm_soph(rms_buffer, hidden_states, residual)

        return rms_buffer


class Qwen2ForCausalLM(torch.nn.Module):
    def __init__(self, prefix: str, config, weights):
        super().__init__()

        if not prefix:
            prefix = "model"
        else:
            prefix = f"{prefix}.model"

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
                torch.bfloat16,
                process_group=weights.process_group,
                aliases=weights.aliases,
                weights_loader=dequant_weights_loader,
            )

        self.model = Qwen2Model(prefix, config, weights, dequant_weights)
        self.lm_head = SpeculativeHead.load(
            config,
            prefix="lm_head",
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
        input_lengths: torch.Tensor,
        max_s: int,
        prefill_cache_indices: Optional[torch.Tensor] = None,
        lm_head_indices: Optional[torch.Tensor] = None,
        adapter_data: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if input_ids.dtype != torch.int32:
            input_ids = input_ids.to(torch.int32)
        input_lengths = input_lengths.input_lengths if isinstance(input_lengths, Seqlen) else input_lengths
        true_max_s = max_s
        if prefill_cache_indices is not None:
            # Slots also need to be sliced as it has the same size as the whole kv tensor
            slots = slots[prefill_cache_indices]
        # TODO:
        # elif self.max_past is not None:
        #     # Clamp in decode mode as paged attention requires clamped values whereas the flash attention
        #     # kernel requires the true values
        #     input_lengths = torch.clamp(input_lengths, max=self.max_past_tensor,min=-1)

        hidden_states = self.model(
            input_ids,
            position_ids,
            cu_seqlen_prefill,
            kv_cache,
            block_tables,
            slots,
            input_lengths,
            max_s,
            true_max_s,
            prefill_cache_indices,
        )
        if lm_head_indices is not None:
            hidden_states = hidden_states[lm_head_indices]
        logits = self.lm_head(hidden_states)
        return logits
