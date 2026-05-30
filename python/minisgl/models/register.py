import importlib

from .config import ModelConfig

_MODEL_REGISTRY = {
    "LlamaForCausalLM": (".llama", "LlamaForCausalLM"),
    "Qwen2ForCausalLM": (".qwen2", "Qwen2ForCausalLM"),
    "Qwen3ForCausalLM": (".qwen3", "Qwen3ForCausalLM"),
    "Qwen3MoeForCausalLM": (".qwen3_moe", "Qwen3MoeForCausalLM"),
    "MistralForCausalLM": (".mistral", "MistralForCausalLM"),
    "Mistral3ForConditionalGeneration": (".mistral", "MistralForCausalLM"),
    "LlavaForConditionalGeneration": (".llava", "LlavaForConditionalGeneration"),
}

# Architectures whose model class consumes the vision_tower.* / projector
# weights. Other (text) architectures ignore those weights even when the
# checkpoint is a VLM (e.g. loading Mistral3 as text-only).
MULTIMODAL_ARCHS = {"LlavaForConditionalGeneration"}


def is_registered(model_architecture: str) -> bool:
    return model_architecture in _MODEL_REGISTRY


def select_architecture(routing_architectures: list[str], fallback: str) -> str:
    return next((a for a in routing_architectures if a in _MODEL_REGISTRY), fallback)


def get_model_class(model_architecture: str, model_config: ModelConfig):
    if model_architecture not in _MODEL_REGISTRY:
        raise ValueError(f"Model architecture {model_architecture} not supported")
    module_path, class_name = _MODEL_REGISTRY[model_architecture]
    module = importlib.import_module(module_path, package=__package__)
    model_cls = getattr(module, class_name)
    return model_cls(model_config)


__all__ = ["get_model_class", "is_registered", "select_architecture", "MULTIMODAL_ARCHS"]
