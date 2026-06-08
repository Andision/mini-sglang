from __future__ import annotations

import base64
import io
from typing import Dict, List, Optional, Tuple

import torch
from minisgl.message import TokenizeMsg
from transformers import PreTrainedTokenizerBase
from transformers.processing_utils import ProcessorMixin

TokenizeResult = Tuple[torch.Tensor, Optional[torch.Tensor]]  # (input_ids, pixel_values)


def _extract_image_urls(text: str | List[Dict]) -> List[str]:
    """Collect OpenAI ``image_url`` refs (in order) from a chat-messages list.

    Returns [] for a plain-string prompt or text-only chat.
    """
    if not isinstance(text, list):
        return []
    urls: List[str] = []
    for message in text:
        content = message.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    urls.append(part["image_url"]["url"])
    return urls


def _to_hf_conversation(text: List[Dict]) -> List[Dict]:
    """Convert OpenAI messages to the HF multimodal chat format: ``image_url``
    parts become ``{"type": "image"}`` (the processor inserts the placeholder),
    text parts and plain-string contents are preserved."""
    hf_messages: List[Dict] = []
    for message in text:
        content = message.get("content")
        if isinstance(content, list):
            parts: List[Dict] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    parts.append({"type": "image"})
                else:
                    parts.append(part)
            hf_messages.append({"role": message["role"], "content": parts})
        else:
            hf_messages.append(message)
    return hf_messages


def _flatten_text_parts(text: List[Dict]) -> List[Dict]:
    """Collapse OpenAI text content-parts into a single string for text-only chat.

    A message ``content`` may be a list of parts (e.g. ``[{"type": "text",
    "text": "..."}]``) even with no image. Plain chat templates expect string
    content, so join the text parts; messages whose content is already a string
    are passed through unchanged.
    """
    out: List[Dict] = []
    for message in text:
        content = message.get("content")
        if isinstance(content, list):
            joined = "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
            out.append({**message, "content": joined})
        else:
            out.append(message)
    return out


def _load_image(ref: str):
    from PIL import Image

    if ref.startswith("data:"):  # data URI: data:image/...;base64,<payload>
        ref = ref.split(",", 1)[1]
    if ref.startswith("http://") or ref.startswith("https://"):
        import requests

        raw = requests.get(ref, stream=True, timeout=30).raw
        return Image.open(raw).convert("RGB")
    return Image.open(io.BytesIO(base64.b64decode(ref))).convert("RGB")


class TokenizeManager:
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        processor: ProcessorMixin | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.processor = processor

    def _tokenize_text(self, text: str | List[Dict]) -> torch.Tensor:
        if isinstance(text, list):
            prompt = self.tokenizer.apply_chat_template(
                _flatten_text_parts(text), tokenize=False, add_generation_prompt=True
            )
            assert isinstance(prompt, str)
        else:
            prompt = text
        input_ids: torch.Tensor = self.tokenizer.encode(prompt, return_tensors="pt")  # type: ignore
        return input_ids.view(-1).to(torch.int32)

    def _tokenize_multimodal(self, text: List[Dict], image_urls: List[str]) -> TokenizeResult:
        assert self.processor is not None, "received an image request but model has no processor"
        images = [_load_image(u) for u in image_urls]
        prompt = self.processor.apply_chat_template(
            _to_hf_conversation(text), tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(images=images, text=prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].view(-1).to(torch.int32)
        pixel_values = inputs["pixel_values"]  # CPU float [num_images, C, H, W]
        return input_ids, pixel_values

    def tokenize(self, msgs: List[TokenizeMsg]) -> List[TokenizeResult]:
        results: List[TokenizeResult] = []
        # TODO: batch tokenization
        for msg in msgs:
            image_urls = _extract_image_urls(msg.text)
            if image_urls:
                results.append(self._tokenize_multimodal(msg.text, image_urls))  # type: ignore
            else:
                results.append((self._tokenize_text(msg.text), None))
        return results
