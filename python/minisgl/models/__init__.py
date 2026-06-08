from .base import BaseLLMModel
from .config import ModelConfig, RotaryConfig
from .register import get_model_class, is_registered
from .weight import load_weight


def create_model(model_config: ModelConfig) -> BaseLLMModel:
    # Prefer the top-level architecture (e.g. a multimodal wrapper such as
    # "LlavaForConditionalGeneration") when it is registered; otherwise fall
    # back to the (text) architecture. This keeps loading a VLM checkpoint as
    # text-only working when its multimodal arch is not implemented.
    arch = next(
        (a for a in model_config.routing_architectures if is_registered(a)),
        model_config.architectures[0],
    )
    return get_model_class(arch, model_config)


__all__ = ["create_model", "load_weight", "RotaryConfig"]
