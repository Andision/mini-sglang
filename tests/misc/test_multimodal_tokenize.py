from __future__ import annotations

import base64
import io

from minisgl.tokenizer.tokenize import (
    _extract_image_urls,
    _flatten_text_parts,
    _load_image,
    _to_hf_conversation,
)
from minisgl.utils import call_if_main


def _png_data_uri(size=(7, 11)) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", size, (10, 20, 30)).save(buf, format="PNG")
    payload = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/png;base64,{payload}"


@call_if_main()
def test_extract_image_urls():
    # plain string prompt -> no images
    assert _extract_image_urls("hello") == []
    # text-only chat -> no images
    assert _extract_image_urls([{"role": "user", "content": "hi"}]) == []
    # single image part
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "http://a/x.jpg"}},
                {"type": "text", "text": "what?"},
            ],
        }
    ]
    assert _extract_image_urls(msgs) == ["http://a/x.jpg"]
    # multiple images keep order across messages
    msgs2 = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "u1"}}]},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "u2"}}]},
    ]
    assert _extract_image_urls(msgs2) == ["u1", "u2"]


@call_if_main()
def test_to_hf_conversation():
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "http://a/x.jpg"}},
                {"type": "text", "text": "what?"},
            ],
        },
        {"role": "system", "content": "be terse"},
    ]
    hf = _to_hf_conversation(msgs)
    # image_url -> {"type": "image"}; text part and plain-string content preserved
    assert hf[0]["content"][0] == {"type": "image"}
    assert hf[0]["content"][1] == {"type": "text", "text": "what?"}
    assert hf[1] == {"role": "system", "content": "be terse"}


@call_if_main()
def test_load_image_data_uri():
    from PIL import Image

    img = _load_image(_png_data_uri((7, 11)))
    assert isinstance(img, Image.Image)
    assert img.mode == "RGB"
    assert img.size == (7, 11)

    # bare base64 (no data: prefix) is also accepted
    raw_b64 = _png_data_uri((5, 9)).split(",", 1)[1]
    img2 = _load_image(raw_b64)
    assert img2.size == (5, 9)


@call_if_main()
def test_flatten_text_parts():
    # text-only content-parts (no image) collapse to a single string so plain
    # chat templates (which expect string content) don't choke on a list.
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "hello "},
                {"type": "text", "text": "world"},
            ],
        },
        {"role": "system", "content": "be terse"},  # plain string preserved
    ]
    flat = _flatten_text_parts(msgs)
    assert flat[0] == {"role": "user", "content": "hello world"}
    assert flat[1] == {"role": "system", "content": "be terse"}
