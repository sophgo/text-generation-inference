from typing import List, Optional, Tuple, Union

import torch
import torch.utils.checkpoint
from torch import nn

from transformers.activations import ACT2FN
from transformers.image_processing_utils import select_best_resolution

from text_generation_server.models.custom_modeling.vlm import (
    load_text_model,
    load_vision_model,
)
from text_generation_server.layers import (
    TensorParallelColumnLinear,
    TensorParallelRowLinear,
)
import soph_config
import torch_tpu
from loguru import logger
import time
import pdb
max_record_num = 40960

def get_anyres_image_grid_shape(image_size, grid_pinpoints, patch_size):
    """
    Calculate the shape of the image patch grid after the preprocessing for images of any resolution.

    Args:
        image_size (`tuple`):
            The size of the input image in the format (height, width).
        grid_pinpoints (`List`):
            A list containing possible resolutions. Each item in the list should be a tuple or list
            of the form `(height, width)`.
        patch_size (`int`):
            The size of each image patch.

    Returns:
        tuple: The shape of the image patch grid in the format (height, width).
    """
    if not isinstance(grid_pinpoints, list):
        raise ValueError("grid_pinpoints should be a list of tuples or lists")

    height, width = select_best_resolution(image_size, grid_pinpoints)
    return height // patch_size, width // patch_size


def unpad_image(tensor, original_size):
    """
    Unpads a PyTorch tensor of a padded and resized image.

    Args:
        tensor (`torch.Tensor`):
            The image tensor, assumed to be of shape (num_channels, height, width).
        original_size (`tuple`):
            The original size of the image (height, width).

    Returns:
        `torch.Tensor`: The unpadded image tensor.
    """
    original_height, original_width = original_size
    current_height, current_width = tensor.shape[1:]

    original_aspect_ratio = original_width / original_height
    current_aspect_ratio = current_width / current_height

    if original_aspect_ratio > current_aspect_ratio:
        scale_factor = current_width / original_width
        new_height = int(original_height * scale_factor)
        padding = (current_height - new_height) // 2
        unpadded_tensor = tensor[:, padding : current_height - padding, :]
    else:
        scale_factor = current_height / original_height
        new_width = int(original_width * scale_factor)
        padding = (current_width - new_width) // 2
        unpadded_tensor = tensor[:, :, padding : current_width - padding]

    return unpadded_tensor


# Copied from transformers.models.llava.modeling_llava.LlavaMultiModalProjector with Llava->LlavaNext
class LlavaNextMultiModalProjector(nn.Module):
    def __init__(self, prefix, config, weights):
        super().__init__()

        self.linear_1 = TensorParallelColumnLinear.load(
            prefix=f"{prefix}.linear_1", config=config, weights=weights, bias=True
        )
        self.act = ACT2FN[config.projector_hidden_act]
        self.linear_2 = TensorParallelRowLinear.load(
            prefix=f"{prefix}.linear_2", config=config, weights=weights, bias=True
        )

    def forward(self, image_features):
        logger.info("***inside LlavaNextMultiModalProjector ***")
        hidden_states = self.linear_1(image_features)
        hidden_states = self.act(hidden_states)
        hidden_states = self.linear_2(hidden_states)
        logger.info("***LlavaNextMultiModalProjector returned shape and stride:", hidden_states.shape, hidden_states.stride())
        return hidden_states

"""
Modified to call soph op: torch.ops.my_ops.llava_mlp()
"""
class SophLlavaNextMultiModalProjector(nn.Module):
    def __init__(self, prefix, config, weights):
        super().__init__()
        self.w1 = weights.get_sharded(f"{prefix}.linear_1.weight", dim=0, to_device=False).transpose(0,1).contiguous().to('tpu')
        #self.act = ACT2FN[config.projector_hidden_act]
        self.b1 = weights.get_sharded(f"{prefix}.linear_1.bias", dim=0, to_device=False).contiguous().to('tpu')
        self.w2 = weights.get_sharded(f"{prefix}.linear_2.weight", dim=1, to_device=False).transpose(0,1).contiguous().to('tpu')
        self.b2 = weights.get_sharded(f"{prefix}.linear_2.bias", dim=0, to_device=False).contiguous().to('tpu')

    def forward(self, image_features):
        image_features = image_features.contiguous()
        output = torch.empty(image_features.shape[0], image_features.shape[1], self.w2.shape[1], dtype=self.w1.dtype, device = 'tpu')
        torch.ops.my_ops.llava_mlp(image_features,
                                   self.w1, self.w2,
                                   self.b1, self.b2,
                                   output)
        #logger.info(f"***SophLlavaNextMultiModalProjector returned shape and stride:, {output.shape}, {output.stride()}")
        return output

class LlavaNextForConditionalGeneration(nn.Module):
    def __init__(self, prefix, config, weights):
        super().__init__()
        config.vision_config.quantize = config.quantize
        vision_config = config.vision_config
        # Instead of selecting in hidden_states[-2].
        # Instead compute only the n -2 + 1 layers and don't pool
        if config.vision_feature_layer < 0:
            vision_config.num_hidden_layers += config.vision_feature_layer + 1
        else:
            vision_config.num_hidden_layers = config.vision_feature_layer + 1
        self.vision_tower = load_vision_model(
            prefix="vision_tower" if not prefix else f"{prefix}.vision_tower",
            config=config.vision_config,
            weights=weights,
        )

        #self.multi_modal_projector = LlavaNextMultiModalProjector( prefix="multi_modal_projector", config=config, weights=weights)
        self.multi_modal_projector = SophLlavaNextMultiModalProjector( prefix="multi_modal_projector", config=config, weights=weights)
        self.image_newline = weights.get_tensor("image_newline")
        self.vocab_size = config.text_config.vocab_size
        self.config = config
        config.text_config.quantize = config.quantize
        config.text_config.speculator = config.speculator

        self.text_model = load_text_model(
            prefix="language_model" if not prefix else f"{prefix}.language_model",
            config=config.text_config,
            weights=weights,
        )
        
        self.pad_token_id = (
            config.pad_token_id if config.pad_token_id is not None else -1
        )

    def _merge_input_ids_with_image_features(
        self,
        input_ids: torch.Tensor,
        inputs_embeds: torch.Tensor,
        image_features: torch.Tensor,
    ):
        """In place merges in vision_embeddings with inputs_embeds."""
        mask = input_ids == self.config.image_token_index
        logger.info(f"***input_ids: {input_ids.shape}; {input_ids}; 32000 num:{(input_ids.cpu() == 32000).sum().item()}")
        logger.info(f"***True num: {torch.sum(mask.cpu())}")
        logger.info(f"***image_features.shape, {image_features.shape}")
        logger.info(f"***inputs_embeds.shape, {inputs_embeds.shape}")
        #logger.info(f"***inputs_embeds[mask], {inputs_embeds[mask]}")
        # Let's pray we have enabled enough slots !
        try:
            inputs_embeds[mask] = image_features.view(-1, image_features.shape[-1])
        except Exception as e:
            raise RuntimeError(
                f"Cannot fill images right now. If error happens at warmup, make sure you have enough `--max-input-tokens`  to handle images. If error happens at regular runtime, please fill in an issue: {e}"
            )
        return inputs_embeds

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
        prefill_cache_indices: Optional[torch.Tensor],
        lm_head_indices: Optional[torch.Tensor] = None,
        pixel_values: torch.FloatTensor = None,
        # Unused for this model
        pixel_attention_mask=None,
        image_sizes: Optional[torch.Tensor] = None,
        adapter_data: Optional[torch.Tensor] = None,
    ):
        if input_ids.dtype != torch.int32:
            input_ids = input_ids.to(torch.int32)
        inputs_embeds = self.text_model.embed_tokens(input_ids)
        if pixel_values is not None and len(pixel_values) > 0:
            # num_special_image_tokens = (input_ids == self.config.image_token_index).sum()
            # assert num_special_image_tokens == len(pixel_values), f"Received {num_special_image_tokens} for {len(pixel_values)} images, this is invalid"
            # 1. Extract the input embeddings

            # 2. Merge text and images
            num_images, num_patches, channels, height, width = pixel_values.shape
            pixel_values = pixel_values.view(
                num_images * num_patches, channels, height, width
            )
            image_features = self.vision_tower(pixel_values)
            """
            for i in range(2):
                if i == 1:
                    #generate profile for the second inference process.
                    #torch.ops.my_ops.enable_profile(max_record_num, True)  # enable profile with cmd
                    logger.info(f"****** vision tower + multimodal projector loop {i}*****")
                    image_features = self.vision_tower(pixel_values)
                    #torch.ops.my_ops.disable_profile()
                    logger.info(f"****** vision tower + multimodal projector loop {i} finished*****")
                    continue
                logger.info(f"****** vision tower + multimodal projector loop {i}*****")
                image_features = self.vision_tower(pixel_values)
                logger.info(f"****** vision tower + multimodal projector loop {i} finished*****")
            """

            # selected_image_feature = image_features.hidden_states[self.config.vision_feature_layer]
            # Already done within the clip model
            selected_image_feature = image_features.last_hidden_state

            if self.config.vision_feature_select_strategy == "default":
                selected_image_feature = selected_image_feature[:, 1:]
            elif self.config.vision_feature_select_strategy == "full":
                selected_image_feature = selected_image_feature
            else:
                raise RuntimeError(
                    f"Strategy `{self.config.vision_feature_select_strategy}` is not supported/valid."
                )
            image_features = self.multi_modal_projector(selected_image_feature)
            logger.info(f"finish multi_modal_projector")
            logger.info(f"start postprocessing and mering text + image")
            # split up image_features for each of the individual images
            # hence we get a list of image_features, each of shape (5, num_patches, hidden_size)
            # if we assume each image has 5 image features (base image + 4 patches)
            split_sizes = [num_patches] * num_images
            image_features = torch.split(image_features, split_sizes, dim=0)

            # NOTE we only support multimodal_patch_merge_type == "spatial_unpad"
            height = width = (
                self.config.vision_config.image_size
                // self.config.vision_config.patch_size
            )
            logger.info(f"***height = {height}, width = {width}")
            new_image_features = []
            for image_idx, image_feature in enumerate(image_features):
                logger.info(f"***img_idx, img_feature shape:, {image_idx}, {image_feature.shape}, img_feature stride:, {image_feature.stride()}")
                if image_feature.shape[0] > 1:
                    base_image_feature = image_feature[0]
                    image_feature = image_feature[1:]

                    if height * width != base_image_feature.shape[0]:
                        raise ValueError(
                            "The number of patches is not consistent with the image size."
                        )

                    # Dimensions are intentionally swapped to be bug-compatible with
                    # upstream: https://github.com/LLaVA-VL/LLaVA-NeXT/issues/59
                    num_patch_width, num_patch_height = get_anyres_image_grid_shape(
                        image_sizes[image_idx],
                        self.config.image_grid_pinpoints,
                        self.config.vision_config.image_size,
                    )
                    image_feature = image_feature.view(
                        num_patch_height, num_patch_width, height, width, -1
                    )
                    logger.info(f"***image_feature shape: {image_feature.shape}")

                    image_feature = image_feature.permute(4, 0, 2, 1, 3).contiguous()
                    logger.info(f"***image_feature shape: {image_feature.shape}")
                    image_feature = image_feature.flatten(1, 2).flatten(2, 3)
                    logger.info(f"***image_feature shape: {image_feature.shape}")
                    image_feature = unpad_image(image_feature, image_sizes[image_idx])
                    logger.info(f"***image_feature shape: {image_feature.shape}")

                    image_feature = torch.cat(
                        (
                            image_feature,
                            self.image_newline[:, None, None].expand(
                                *image_feature.shape[:-1], 1
                            ),
                        ),
                        dim=-1,
                    )
                    image_feature = image_feature.flatten(1, 2).transpose(0, 1)
                    image_feature = torch.cat(
                        (base_image_feature, image_feature), dim=0
                    )

                    logger.info(f"***iamge_feature shape after cat:, {image_feature.shape},{image_feature.stride()}")
                else:
                    image_feature = image_feature[0]
                    image_feature = torch.cat(
                        (image_feature, self.image_newline[None]), dim=0
                    )
                new_image_features.append(image_feature)
            logger.info(f'***new_image_features extracting finished***')
            image_features = torch.stack(new_image_features, dim=0)
            #pdb.set_trace()
            logger.info(f'***Image_features stacked***')
            logger.info(f"***iamge_features shape after stack:, list len:{len(image_features)}, {image_features.shape},{image_features.stride()}")
            inputs_embeds = self._merge_input_ids_with_image_features(
                input_ids, inputs_embeds, image_features
            )

        logger.info(f'***Image feature merged with text, calling text model***')
        logger.info(f"***paras for calling llama: inputs_embeds-{inputs_embeds.shape}; max_s-{max_s};")
        hidden_states = self.text_model.model(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            cu_seqlen_prefill=cu_seqlen_prefill,
            kv_cache=kv_cache,
            block_tables=block_tables,
            slots=slots,
            input_lengths=input_lengths,
            max_s=max_s,
            true_max_s=max_s,
            prefill_cache_indices=None,
            adapter_data=adapter_data,
        )
        if lm_head_indices is not None:
            hidden_states = hidden_states[lm_head_indices]
        logits, speculative_logits = self.text_model.lm_head(hidden_states)
        logger.info(f'***Text_model.model finished, returning***')
        #logger.info(f'***logits: {logits},speculative_logits:{speculative_logits}***')
        return logits, speculative_logits
