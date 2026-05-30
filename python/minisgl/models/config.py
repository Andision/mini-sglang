from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict

from transformers import PretrainedConfig


def _extract_vision_kwargs(config: PretrainedConfig) -> Dict[str, Any]:
    """Pull vision-language fields off a (possibly multimodal) top-level config.

    Returns an empty dict for text-only configs.
    """
    vision_config = getattr(config, "vision_config", None)
    if vision_config is None:
        return {}
    return {
        "vision_config": vision_config,
        "image_token_index": getattr(config, "image_token_index", -1),
        "vision_feature_layer": getattr(config, "vision_feature_layer", -2),
        "vision_feature_select_strategy": getattr(
            config, "vision_feature_select_strategy", "default"
        ),
        "projector_hidden_act": getattr(config, "projector_hidden_act", "gelu"),
    }


@dataclass(frozen=True)
class RotaryConfig:
    head_dim: int
    rotary_dim: int
    max_position: int
    base: float
    scaling: Dict[str, Any] | None


@dataclass(frozen=True)
class ModelConfig:
    num_layers: int
    num_qo_heads: int
    num_kv_heads: int
    head_dim: int
    hidden_size: int
    vocab_size: int
    intermediate_size: int
    rms_norm_eps: float
    rotary_config: RotaryConfig
    hidden_act: str
    tie_word_embeddings: bool
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    norm_topk_prob: bool
    model_type: str
    architectures: list[str]
    # Architecture name used for model-class routing. For multimodal checkpoints
    # this is the top-level arch (e.g. "LlavaForConditionalGeneration"); for
    # plain text models it equals ``architectures``.
    routing_architectures: list[str] = field(default_factory=list)
    # Vision-language fields; only populated for multimodal checkpoints.
    vision_config: PretrainedConfig | None = None
    image_token_index: int = -1
    vision_feature_layer: int = -2
    vision_feature_select_strategy: str = "default"
    projector_hidden_act: str = "gelu"

    @property
    def is_moe(self) -> bool:
        return "moe" in self.model_type

    @property
    def is_multimodal(self) -> bool:
        return self.vision_config is not None

    @classmethod
    def from_hf(cls, config: PretrainedConfig) -> ModelConfig:
        # Capture top-level (possibly multimodal) info BEFORE descending into
        # text_config, since the descent overwrites ``architectures``.
        top_architectures = getattr(config, "architectures", None)
        vision_kwargs = _extract_vision_kwargs(config)

        if hasattr(config, "text_config") and config.text_config is not None:
            top = config
            config = config.text_config
            for attr in ("architectures", "rope_theta", "rope_scaling"):
                if not getattr(config, attr, None) and getattr(top, attr, None):
                    setattr(config, attr, getattr(top, attr))

        num_kv_heads = getattr(config, "num_key_value_heads", config.num_attention_heads)
        head_dim = (
            getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        )
        tie_word_embeddings = getattr(config, "tie_word_embeddings", False)
        model_type = getattr(config, "model_type", "llama")
        num_experts = getattr(config, "num_local_experts", getattr(config, "num_experts", 0))
        num_experts_per_tok = getattr(config, "num_experts_per_tok", 0)
        moe_intermediate_size = getattr(config, "moe_intermediate_size", 0)
        norm_topk_prob = getattr(config, "norm_topk_prob", False)
        architectures = getattr(config, "architectures", ["LlamaForCausalLM"])

        # Llama/Qwen: rope_theta is a direct attr; Mistral: it's inside rope_scaling dict
        rope_scaling = getattr(config, "rope_scaling", None)
        rope_theta = getattr(config, "rope_theta", None) or rope_scaling["rope_theta"]

        return cls(
            num_layers=config.num_hidden_layers,
            num_qo_heads=config.num_attention_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            hidden_size=config.hidden_size,
            vocab_size=config.vocab_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            rms_norm_eps=config.rms_norm_eps,
            tie_word_embeddings=tie_word_embeddings,
            rotary_config=RotaryConfig(
                head_dim=head_dim,
                rotary_dim=head_dim,
                max_position=config.max_position_embeddings,
                base=rope_theta,
                scaling=rope_scaling,
            ),
            num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok,
            moe_intermediate_size=moe_intermediate_size,
            norm_topk_prob=norm_topk_prob,
            model_type=model_type,
            architectures=architectures,
            routing_architectures=(top_architectures or architectures),
            **vision_kwargs,
        )
