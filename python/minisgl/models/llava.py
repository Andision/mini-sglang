from __future__ import annotations

from typing import TYPE_CHECKING, Dict

import torch
import torch.nn as nn
from minisgl.core import get_global_ctx
from minisgl.layers import ParallelLMHead
from minisgl.utils import nvtx_annotate
from transformers import CLIPVisionModel
from transformers.activations import ACT2FN

from .base import BaseLLMModel
from .llama import LlamaModel

if TYPE_CHECKING:
    from transformers import CLIPVisionConfig

    from .config import ModelConfig


_VISION_PREFIX = "vision_tower."
_PROJECTOR_PREFIX = "multi_modal_projector."


class LlavaMultiModalProjector(nn.Module):
    """The 2-layer MLP that maps CLIP patch features into the LLM hidden space.

    Mirrors ``transformers.models.llava.LlavaMultiModalProjector`` so the
    checkpoint keys (``multi_modal_projector.linear_1/linear_2 .weight/.bias``)
    load verbatim.
    """

    def __init__(self, vision_hidden_size: int, text_hidden_size: int, projector_act: str):
        super().__init__()
        self.linear_1 = nn.Linear(vision_hidden_size, text_hidden_size, bias=True)
        self.act = ACT2FN[projector_act]
        self.linear_2 = nn.Linear(text_hidden_size, text_hidden_size, bias=True)

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        return self.linear_2(self.act(self.linear_1(image_features)))


def _scatter_image_features(
    inputs_embeds: torch.Tensor,
    input_ids: torch.Tensor,
    image_features: torch.Tensor,
    reqs: list,
    image_token_index: int,
) -> torch.Tensor:
    """Place each image request's features onto ITS OWN ``<image>`` positions.

    ``input_ids`` is the per-request extend tokens concatenated in ``reqs`` order,
    and ``image_features`` (P tokens per image) was gathered in the same order.
    Scoping the scatter per request means a text-only request that happens to
    carry literal ``<image>`` tokens (``image_token_index``) keeps its ordinary
    embeddings instead of inflating the placeholder count and crashing a mixed
    batch. Mutates and returns ``inputs_embeds``.
    """
    feat_off = 0
    tok_off = 0
    for req in reqs:
        n = req.extend_len
        if req.pixel_values is not None:
            local = input_ids[tok_off : tok_off + n] == image_token_index
            idx = torch.nonzero(local, as_tuple=True)[0] + tok_off
            inputs_embeds[idx] = image_features[feat_off : feat_off + idx.numel()].to(
                inputs_embeds.dtype
            )
            feat_off += idx.numel()
        tok_off += n
    assert feat_off == image_features.shape[0], (
        f"consumed image features ({feat_off}) != produced ({image_features.shape[0]})"
    )
    return inputs_embeds


class LlavaForConditionalGeneration(BaseLLMModel):
    """LLaVA-1.5 (e.g. ``llava-hf/llava-1.5-7b-hf``).

    Composition:
      * ``self.vision_tower`` / ``self.multi_modal_projector`` -- plain
        ``nn.Module`` objects (NOT ``BaseOP``). The ``BaseOP`` state-dict
        traversal ignores non-``BaseOP``/non-tensor attributes, so these are
        loaded through the dedicated path in :meth:`load_state_dict` instead of
        the prefix-based mechanism.
      * ``self.model`` (``LlamaModel``) and ``self.lm_head`` -- ``BaseOP`` parts
        loaded by the normal mini-sglang weight loader. The checkpoint keys
        ``language_model.model.*`` / ``language_model.lm_head.*`` arrive here
        already stripped of the ``language_model.`` prefix (see ``weight.py``).

    Vision encoding only happens during prefill (``batch.pixel_values`` is set);
    decode batches carry no images, so CUDA-graph replay of decode is unaffected.
    """

    def __init__(self, config: ModelConfig):
        assert config.vision_config is not None, "LLaVA requires a vision_config"
        self.model = LlamaModel(config)
        self.lm_head = ParallelLMHead(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
            tie_word_embeddings=config.tie_word_embeddings,
            tied_embedding=self.model.embed_tokens if config.tie_word_embeddings else None,
        )

        # Built lazily in load_state_dict (which runs OUTSIDE the meta-device
        # context used for BaseOP construction), so the HF modules get real
        # tensors on the target device instead of meta tensors.
        self.vision_tower: CLIPVisionModel | None = None
        self.multi_modal_projector: LlavaMultiModalProjector | None = None

        self._vision_config: CLIPVisionConfig = config.vision_config
        self._text_hidden_size = config.hidden_size
        self._image_token_index = config.image_token_index
        self._vision_feature_layer = config.vision_feature_layer
        self._vision_feature_select_strategy = config.vision_feature_select_strategy
        self._projector_act = config.projector_hidden_act
        super().__init__()

    # ------------------------------------------------------------------ #
    # Weight loading
    # ------------------------------------------------------------------ #
    def load_state_dict(
        self,
        state_dict: Dict[str, torch.Tensor],
        *,
        prefix: str = "",
        _internal: bool = False,
    ) -> None:
        # 1. Peel off the vision-tower and projector weights (replicated across
        #    TP ranks, i.e. full tensors, see weight.py) and load them into the
        #    HF modules. The remaining keys belong to the LLM (model.* /
        #    lm_head.*) and are handled by the BaseOP machinery below.
        vt_sd: Dict[str, torch.Tensor] = {}
        proj_sd: Dict[str, torch.Tensor] = {}
        for key in list(state_dict.keys()):
            if key.startswith(_VISION_PREFIX):
                vt_sd[key[len(_VISION_PREFIX) :]] = state_dict.pop(key)
            elif key.startswith(_PROJECTOR_PREFIX):
                proj_sd[key[len(_PROJECTOR_PREFIX) :]] = state_dict.pop(key)

        assert vt_sd, "LLaVA checkpoint is missing 'vision_tower.*' weights"
        assert proj_sd, "LLaVA checkpoint is missing 'multi_modal_projector.*' weights"

        sample = next(iter(proj_sd.values()))
        device, dtype = sample.device, sample.dtype

        self.vision_tower = CLIPVisionModel(self._vision_config).to(device=device, dtype=dtype)
        # strict=False: HF CLIP registers a non-persistent ``position_ids``
        # buffer that is absent from the checkpoint; everything else must match.
        missing, unexpected = self.vision_tower.load_state_dict(vt_sd, strict=False)
        assert not unexpected, f"Unexpected vision_tower keys: {unexpected}"
        assert all("position_ids" in m for m in missing), f"Missing vision_tower keys: {missing}"
        self.vision_tower.eval()

        self.multi_modal_projector = LlavaMultiModalProjector(
            vision_hidden_size=self._vision_config.hidden_size,
            text_hidden_size=self._text_hidden_size,
            projector_act=self._projector_act,
        ).to(device=device, dtype=dtype)
        self.multi_modal_projector.load_state_dict(proj_sd)
        self.multi_modal_projector.eval()

        # 2. Hand the remaining (LLM) keys to the prefix-based loader.
        super().load_state_dict(state_dict, prefix=prefix, _internal=_internal)

    # ------------------------------------------------------------------ #
    # Forward
    # ------------------------------------------------------------------ #
    @nvtx_annotate("VisionTower")
    def _encode_images(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """pixel_values [num_images, 3, H, W] -> image_features [num_images * P, hidden]."""
        assert self.vision_tower is not None and self.multi_modal_projector is not None
        outputs = self.vision_tower(pixel_values, output_hidden_states=True)
        features = outputs.hidden_states[self._vision_feature_layer]
        if self._vision_feature_select_strategy in ("default", "patch"):
            features = features[:, 1:]  # drop the CLS token
        features = self.multi_modal_projector(features)
        return features.reshape(-1, features.shape[-1])

    def forward(self) -> torch.Tensor:
        batch = get_global_ctx().batch
        input_ids = batch.input_ids
        inputs_embeds = self.model.embed_tokens.forward(input_ids)

        pixel_values = batch.pixel_values
        if pixel_values is not None and pixel_values.numel() > 0:
            image_features = self._encode_images(pixel_values)
            inputs_embeds = _scatter_image_features(
                inputs_embeds.clone(),
                input_ids,
                image_features,
                batch.reqs,
                self._image_token_index,
            )

        hidden = self.model.forward_embeds(inputs_embeds)
        return self.lm_head.forward(hidden)


__all__ = ["LlavaForConditionalGeneration"]
