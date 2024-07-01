# coding=utf-8

import torch
import torch.distributed

from torch import nn
from transformers.configuration_utils import PretrainedConfig
from typing import Optional, List, Tuple

from text_generation_server.utils.layers import (
    PositionRotaryEmbedding,
    TensorParallelRowLinear,
    TensorParallelColumnLinear,
    TensorParallelEmbedding,
    TensorParallelHead,
    get_linear,
)

import soph_config
import torch_tpu
from loguru import logger

import torch.nn.functional as F


class LlamaConfig(PretrainedConfig):
    def __init__(
        self,
        vocab_size=32000,
        hidden_size=4096,
        intermediate_size=11008,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=None,
        hidden_act="silu",
        max_position_embeddings=2048,
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        use_cache=True,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        pretraining_tp=1,
        tie_word_embeddings=False,
        rope_scaling=None,
        rope_theta=10000.0,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads

        # for backward compatibility
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads

        self.num_key_value_heads = num_key_value_heads
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.pretraining_tp = pretraining_tp
        self.use_cache = use_cache
        self.rope_scaling = rope_scaling
        self.rope_theta = rope_theta

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


class SophLlamaRMSNorm(nn.Module):
    def __init__(self, prefix, weights, eps=1e-6):
        super().__init__()
        weight = weights.get_tensor(f"{prefix}.weight")
        self.weight = nn.Parameter(weight)
        self.variance_epsilon = eps

    def forward(self, hidden_states, residual=None):
        if residual is not None:
            hidden_states += residual
        residual = hidden_states

        # RMSNorm will be computed on CPU due to precission problem
        # TODO fix precission problem of RMSNorm
        device = hidden_states.device
        hidden_states = hidden_states.cpu()
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(
            variance + self.variance_epsilon
        )
        # convert into half-precision if necessary
        if self.weight.dtype in [torch.float16, torch.bfloat16]:
            hidden_states = hidden_states.to(self.weight.dtype)
        output = self.weight.cpu() * hidden_states
        return output.to(device), residual
        # output = torch.empty(hidden_states.shape, dtype = hidden_states.dtype, device = hidden_states.device)
        # torch.ops.my_ops.rmsnorm_forward(hidden_states, self.weight, None, output, hidden_states.dim()-1, self.variance_epsilon)
        # return output, residual


class SophLlamaAttention():
    def __init__(self) -> None:
        '''
        q, k, v (tokens, heads, heads_size)
        kv_cache (blocks, block_size, heads, heads_size)
        cos, sin (tokens, 1, 128)
        input_lengths (first_len, seconde_len, third_len, ...)
        save_slots [[], [], []]
        fetch_slots // prefill: None, decode: [[], [], []]
        slots_size fetch_slots.size(1)
        attention_out (tokens, heads, heads_size)
        mask  // prefill: (max_length, max_length), decode: None
        mask_size max_length
        block_size  // tokens num of one block
        softmax_scale // attention scale
        '''
        pass

    @staticmethod
    def cpu_rope(x, cos, sin, mask_coeff):
        x_temp = torch.concat((x[..., 64:], x[..., :64]), dim=-1)
        x = x * cos + x_temp * mask_coeff * sin
        return x

    @staticmethod
    def cpu_decode_process(attention_out, q, k, v, k_cache, v_cache,
                                        cos, sin, input_lengths, save_slots, fetch_slots, mask,
                                        slots_size, mask_size, block_size, softmax_scale, func_type):

        logger.debug(f'softmax_scale : {softmax_scale}')
        # QK RoPE
        mask_coeff = torch.ones(128, dtype=torch.float16)
        mask_coeff[:64] *= -1.

        kcache_fla = k_cache.flatten(0,1)
        vcache_fla = v_cache.flatten(0,1)
        logger.debug(f'v shape: {v.shape}')
        logger.debug(f'kcache_fla shape: {kcache_fla.shape}')
        logger.debug(f'vcache_fla shape: {vcache_fla.shape}')
        b_res = []
        for i in range(q.shape[0]):
            q_emb = SophLlamaAttention.cpu_rope(q[i], cos, sin, mask_coeff)
            k_emb = SophLlamaAttention.cpu_rope(k[i], cos, sin, mask_coeff)
            kcache_fla[save_slots[i][0]] = k_emb[i]
            vcache_fla[save_slots[i][0]] = v[i]
            # select concat kvcache
            k_cache_sel = kcache_fla[fetch_slots[i][0]:fetch_slots[i][0]+input_lengths[i]]
            v_cache_sel = vcache_fla[fetch_slots[i][0]:fetch_slots[i][0]+input_lengths[i]]
            logger.debug(f'k_cache_sel shape: {k_cache_sel.shape}')
            logger.debug(f'v_cache_sel shape: {v_cache_sel.shape}')
            # calc qk
            q_emb = q_emb[i].unsqueeze(1).contiguous()#[32,1,128]
            k_cache_sel = k_cache_sel.permute(1, 2, 0).contiguous()#[32,128,7]
            v_cache_sel = v_cache_sel.permute(1, 0, 2).contiguous()#[32,7,128]
            logger.debug(f'k_cache_sel shape: {k_cache_sel.shape}')
            logger.debug(f'v_cache_sel shape: {v_cache_sel.shape}')

            q_emb = q_emb.contiguous().to('cuda:0')
            k_cache_sel = k_cache_sel.contiguous().to('cuda:0')
            v_cache_sel = v_cache_sel.contiguous().to('cuda:0')
            res = torch.matmul(q_emb, k_cache_sel) * softmax_scale
            logger.debug(f'res_qk shape: {res.shape}')
            # softmax qk
            res = F.softmax(res, dim=-1)
            res = torch.matmul(res, v_cache_sel)
            res = res.permute(1,0,2).contiguous().cpu()
            logger.debug(f'i: {i}, output shape: {res.shape}')
            b_res.append(res)
        res = torch.concat(b_res, dim=0)
        attention_out.copy_(res)
        logger.debug(f'{attention_out=}')
        logger.debug(f'{attention_out.shape}')


    @staticmethod
    def PrefillProcess(attention_out, q, k, v, k_cache, v_cache,
                      cos, sin, input_lengths, save_slots, fetch_slots, mask,
                      slots_size, mask_size, block_size, softmax_scale):
        torch.ops.my_ops.llama_attention(attention_out, q, k, v, k_cache, v_cache,
                                        cos, sin, input_lengths, save_slots, fetch_slots, mask,
                                        slots_size, mask_size, block_size, softmax_scale, 2)


    @staticmethod
    def DecodeProcess(attention_out, q, k, v, k_cache, v_cache,
                      cos, sin, input_lengths, save_slots, fetch_slots, mask,
                      slots_size, mask_size, block_size, softmax_scale):
        torch.ops.my_ops.llama_attention(attention_out, q, k, v, k_cache, v_cache,
                                         cos, sin, input_lengths, save_slots, fetch_slots, mask,
                                         slots_size, mask_size, block_size, softmax_scale, 3)
        # device = attention_out.device
        # attention_out_tmp = attention_out.contiguous().cpu()
        # k_cache_tmp = k_cache.contiguous().cpu()
        # v_cache_tmp = v_cache.contiguous().cpu()
        # SophLlamaAttention.cpu_decode_process(attention_out_tmp, q.cpu(), k.cpu(), v.cpu(), k_cache_tmp, v_cache_tmp,
        #                                  cos.cpu(), sin.cpu(), input_lengths.cpu(), save_slots.cpu(), fetch_slots.cpu(), mask,
        #                                  slots_size, mask_size, block_size, softmax_scale, 3)
        # logger.error(f'{attention_out_tmp=}')
        # attention_out.copy_(attention_out_tmp.contiguous().to(device))
        # k_cache.copy_(k_cache_tmp.contiguous().to(device))
        # v_cache.copy_(v_cache_tmp.contiguous().to(device))
        # logger.error(f'{attention_out.cpu()}')

    @staticmethod
    def load_attention(config, prefix, weights):
        if config.num_attention_heads != config.num_key_value_heads:
            return SophLlamaAttention._load_gqa(config, prefix, weights)
        else:
            if config.model_type == "baichuan":
                return TensorParallelColumnLinear.load_qkv(
                    config,
                    prefix=f"{prefix}.W_pack",
                    weights=weights,
                    bias=False,
                )
            else:
                return TensorParallelColumnLinear.load_multi(
                    config,
                    prefixes=[f"{prefix}.q_proj", f"{prefix}.k_proj", f"{prefix}.v_proj"],
                    dim=0,
                    weights=weights,
                    bias=False,
                )

    @staticmethod
    def _load_gqa(config, prefix: str, weights):
        assert config.hidden_size % config.num_attention_heads == 0
        assert config.num_attention_heads % weights.process_group.size() == 0

        weight = weights.get_multi_weights_col(
            prefixes=[f"{prefix}.q_proj", f"{prefix}.k_proj", f"{prefix}.v_proj"],
            quantize=config.quantize,
            dim=0,
        )

        if config.quantize not in ["gptq", "awq"]:
            weight = weight.to(dtype=weights.dtype).to(device=weights.device)

            head_size = config.hidden_size // config.num_attention_heads
            num_heads = config.num_attention_heads // weights.process_group.size()
            num_key_value_heads = config.num_key_value_heads // weights.process_group.size()
            assert list(weight.shape) == [
                (num_heads + 2 * num_key_value_heads) * head_size,
                config.hidden_size,
            ], f"{list(weight.shape)} != {[(num_heads + 2 * config.num_key_value_heads) * head_size, config.hidden_size]}"

        return TensorParallelColumnLinear(
            get_linear(weight, bias=None, quantize=config.quantize)
        )

class FlashLlamaAttention(torch.nn.Module):
    def __init__(
        self,
        prefix: str,
        config,
        weights,
    ):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.hidden_size = config.hidden_size
        self.head_size = self.hidden_size // self.num_heads

        self.softmax_scale = self.head_size**-0.5

        if self.num_heads % weights.process_group.size() != 0:
            raise ValueError(
                f"`num_heads` must be divisible by `num_shards` (got `num_heads`: {self.num_heads} "
                f"and `num_shards`: {weights.process_group.size()}"
            )
        self.num_heads = self.num_heads // weights.process_group.size()
        self.num_key_value_heads = (config.num_key_value_heads // weights.process_group.size())

        self.query_key_value = SophLlamaAttention.load_attention(config, prefix, weights)
        self.o_proj = TensorParallelRowLinear.load(
            config,
            prefix=f"{prefix}.o_proj",
            weights=weights,
            bias=False,
        )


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
        mask,
        attn_output
    ):
        qkv = self.query_key_value(hidden_states)
        # if cu_seqlen_prefill is None:
        #     soph_config.torch_tensor_dump(qkv, 'qkv.pth')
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

        # attn_output = torch.empty_like(query)
        # kv_cache[1] => [num_blocks, block_size, num_heads, head_size]
        block_size = kv_cache[1].shape[1]
        if cu_seqlen_prefill is not None:
            # prefill
            save_slots = block_tables * block_size
            fetch_slots = None
            logger.info(f'<save_slots> shape: {save_slots.shape}, value: {save_slots.cpu()}')
            SophLlamaAttention.PrefillProcess(attn_output, query, key, value, kv_cache[0], kv_cache[1],
                                              cos, sin, input_lengths, save_slots, fetch_slots, mask,
                                              block_tables.size(1), max_s, block_size, self.softmax_scale)
        else :
            # decode
            save_slots = slots.unsqueeze(1)
            fetch_slots = block_tables * block_size
            logger.info(f'<save_slots> shape: {save_slots.shape}, value: {save_slots.cpu()}')
            logger.info(f'<fetch_slots> shape: {fetch_slots.shape}, value: {fetch_slots.cpu()}')
            SophLlamaAttention.DecodeProcess(attn_output, query, key, value, kv_cache[0], kv_cache[1],
                                             cos, sin, input_lengths, save_slots, fetch_slots, mask,
                                             block_tables.size(1), max_s, block_size, self.softmax_scale)
        out = self.o_proj(attn_output.view(-1, self.num_heads * self.head_size))
        return out

class SophLlamaMLP(nn.Module):
    def __init__(self, prefix, config, weights):
        super().__init__()
        self.up = weights.get_sharded(f"{prefix}.up_proj.weight", dim=0).transpose(0,1).contiguous()
        self.gate = weights.get_sharded(f"{prefix}.gate_proj.weight", dim=0).transpose(0,1).contiguous()
        self.down = weights.get_sharded(f"{prefix}.down_proj.weight", dim=1).transpose(0,1).contiguous()
        self.process_group = weights.process_group

    def forward(self, x, output):
        # output = torch.empty(x.shape, dtype = x.dtype, device = x.device)
        torch.ops.my_ops.llama_mlp_forward(x, self.up, self.gate, self.down, output)
        if self.process_group.size() > 1:
            torch.distributed.all_reduce(output, group=self.process_group)
        return output

class FlashLlamaLayer(nn.Module):
    def __init__(self, layer_id, config, weights):
        super().__init__()
        prefix = f"model.layers.{layer_id}"
        self.self_attn = FlashLlamaAttention(
            prefix=f"{prefix}.self_attn", config=config, weights=weights
        )
        self.mlp_soph = SophLlamaMLP(prefix=f"{prefix}.mlp", config=config, weights=weights)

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
        mask,
        attn_output_buffer,
        mlp_output
    ):
        logger.info(f'Enter FlashLlamaLayer...')
        logger.info(f'<slots> shape: {slots.shape}, value: {slots.cpu()}')
        normed_hidden_states, res = self.input_layernorm_soph(hidden_states, residual)
        logger.info(f'After input_layernorm_soph, <normed_hidden_states> shape: {normed_hidden_states.shape}')

        # Self Attention
        attn_output = self.self_attn(
            normed_hidden_states,
            cos,
            sin,
            cu_seqlen_prefill,
            kv_cache,
            block_tables,
            slots,
            input_lengths,
            max_s,
            mask,
            attn_output_buffer
        )
        logger.info(f'After self_attn, <attn_output> shape: {attn_output.shape}')

        normed_attn_res_output, attn_res = self.post_attention_layernorm_soph(
            attn_output, res
        )
        logger.info(f'After post_attention_layernorm_soph, <normed_attn_res_output> shape: {normed_attn_res_output.shape}')

        self.mlp_soph(normed_attn_res_output, mlp_output)
        logger.info(f'After mlp_soph, <mlp_output> shape: {mlp_output.shape}')

        return mlp_output, attn_res

class SophTensorEmbedding(nn.Module):
    def __init__(self, prefix: str, weights):
        super().__init__()
        self.weight = weights.get_tensor(f"{prefix}.weight")

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        out = torch.nn.functional.embedding(input, self.weight)

        return out


class FlashLlamaModel(torch.nn.Module):
    def __init__(self, config, weights):
        super().__init__()

        process_group = weights.process_group
        self.tp_rank = process_group.rank()
        self.tp_world_size = process_group.size()
        self.embed_tokens = SophTensorEmbedding(
            prefix="model.embed_tokens", weights=weights
        )

        self.layers = nn.ModuleList(
            [
                FlashLlamaLayer(
                    layer_id,
                    config,
                    weights,
                )
                for layer_id in range(config.num_hidden_layers)
            ]
        )
        self.norm_soph = SophLlamaRMSNorm(prefix="model.norm", weights=weights, eps=config.rms_norm_eps)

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
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seqlen_prefill: Optional[torch.Tensor],
        kv_cache: List[Tuple[torch.Tensor, torch.Tensor]],
        block_tables: torch.Tensor,
        slots: torch.Tensor,
        input_lengths: torch.Tensor,
        max_s: int,
    ) -> torch.Tensor:
        if input_ids.dtype == torch.int64:
            input_ids = input_ids.type(torch.int32)
        hidden_states = self.embed_tokens(input_ids)

        # Get rotary cos and sin for this forward
        # Avoid to index in each layer
        cos, sin = self.rotary_emb.get_cos_sin(
            position_ids, max_s, hidden_states.dtype
        )
        cos = cos.repeat(1, 1, 2).to(input_ids.device)
        sin = sin.repeat(1, 1, 2).to(input_ids.device)

        # mask
        mask = None
        if cu_seqlen_prefill is not None:
            mask = torch.triu(torch.full((max_s, max_s), float('-inf'), dtype=torch.float16), diagonal=1).to(hidden_states.device)

        residual = None
        mlp_output = torch.empty(hidden_states.shape, dtype = hidden_states.dtype, device = hidden_states.device)
        attn_output = torch.empty((hidden_states.shape[0], self.num_heads, self.head_size), dtype = hidden_states.dtype, device = hidden_states.device)
        for i, layer in enumerate(self.layers):
            logger.info(f'Forwarding FlashLlamaLayer {i}...')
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
                attn_output,
                mlp_output,
            )

        hidden_states_norm, _ = self.norm_soph(hidden_states, residual)

        return hidden_states_norm


class FlashLlamaForCausalLM(torch.nn.Module):
    def __init__(self, config, weights):
        super().__init__()

        self.model = FlashLlamaModel(config, weights)
        self.lm_head = TensorParallelHead.load(
            config,
            prefix="lm_head",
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
        input_lengths: torch.Tensor,
        max_s: int,
        lm_head_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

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
        logits = self.lm_head(hidden_states)

        return logits, None
