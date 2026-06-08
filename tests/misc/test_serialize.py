from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
from minisgl.core import SamplingParams
from minisgl.message import BatchBackendMsg, UserMsg
from minisgl.message.utils import deserialize_type, serialize_type
from minisgl.utils import call_if_main, init_logger

logger = init_logger(__name__)


@dataclass
class A:
    x: int
    y: str
    z: List[A]
    w: torch.Tensor


@call_if_main()
def test_serialize_deserialize():

    t = torch.tensor([1, 2, 3], dtype=torch.int32)
    x = A(10, "hello", [A(20, "world", [], t)], t)
    data = serialize_type(x)
    logger.info(data)
    y = deserialize_type({"A": A}, data)
    logger.info(y)

    u = BatchBackendMsg([UserMsg(uid=0, input_ids=t, sampling_params=SamplingParams())])
    result = u.decoder(u.encoder())
    logger.info(u)
    logger.info(result)


@call_if_main()
def test_serialize_nd_tensor():
    # N-D tensors (e.g. multimodal pixel_values [num_images, C, H, W]) must
    # round-trip through the serializer, preserving shape and dtype.
    t = torch.arange(2 * 3 * 4 * 5, dtype=torch.float32).reshape(2, 3, 4, 5)
    restored = deserialize_type({}, serialize_type(t))
    assert restored.shape == t.shape, restored.shape
    assert restored.dtype == t.dtype
    assert torch.equal(restored, t)


@call_if_main()
def test_serialize_usermsg_with_pixel_values():
    input_ids = torch.tensor([1, 2, 3, 32000, 5], dtype=torch.int32)
    pixel_values = torch.randn(1, 3, 8, 8, dtype=torch.float32)
    msg = UserMsg(
        uid=7,
        input_ids=input_ids,
        sampling_params=SamplingParams(),
        pixel_values=pixel_values,
    )
    restored = UserMsg.decoder(msg.encoder())
    assert restored.uid == 7
    assert torch.equal(restored.input_ids, input_ids)
    assert restored.pixel_values is not None
    assert restored.pixel_values.shape == (1, 3, 8, 8)
    assert torch.allclose(restored.pixel_values, pixel_values)

    # text-only requests keep pixel_values == None across (de)serialization
    text_only = UserMsg(uid=8, input_ids=input_ids, sampling_params=SamplingParams())
    assert UserMsg.decoder(text_only.encoder()).pixel_values is None
