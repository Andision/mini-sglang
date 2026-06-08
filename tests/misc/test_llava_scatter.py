"""
Per-request image-feature scatter (LLaVA): an image request's features land only
on its OWN <image> positions, so a text request that carries literal <image>
tokens in the same batch is left untouched (no count inflation, no crash).
"""

from __future__ import annotations

import types

import torch

from minisgl.models.llava import _scatter_image_features


def _req(extend_len: int, has_image: bool):
    return types.SimpleNamespace(
        extend_len=extend_len,
        pixel_values=(torch.empty(0) if has_image else None),
    )


def test_scatter_is_scoped_per_request():
    IMG = 32000
    hidden = 4
    # batch.input_ids = concat of each req's extend tokens, in reqs order:
    #   image req A (n=5): [10, IMG, IMG, IMG, 11]  -> 3 real placeholders
    #   text  req B (n=3): [IMG, 12, IMG]           -> 2 stray literal <image>
    input_ids = torch.tensor([10, IMG, IMG, IMG, 11, IMG, 12, IMG])
    reqs = [_req(5, has_image=True), _req(3, has_image=False)]
    inputs_embeds = torch.zeros(8, hidden)
    image_features = (torch.arange(3 * hidden, dtype=torch.float32) + 1).reshape(3, hidden)

    out = _scatter_image_features(inputs_embeds.clone(), input_ids, image_features, reqs, IMG)

    # A's 3 placeholders (positions 1,2,3) get the 3 features, in order
    assert torch.equal(out[1], image_features[0])
    assert torch.equal(out[2], image_features[1])
    assert torch.equal(out[3], image_features[2])
    # B's stray <image> tokens (positions 5,7) are NOT touched -> ordinary embeds
    assert torch.all(out[5] == 0)
    assert torch.all(out[7] == 0)
    # ordinary tokens untouched
    assert torch.all(out[0] == 0) and torch.all(out[4] == 0) and torch.all(out[6] == 0)


def test_scatter_multiple_image_requests_in_order():
    IMG = 32000
    hidden = 2
    # two image reqs, 2 placeholders each; features consumed in req order
    input_ids = torch.tensor([IMG, IMG, 9, IMG, IMG])
    reqs = [_req(3, has_image=True), _req(2, has_image=True)]
    feats = (torch.arange(4 * hidden, dtype=torch.float32) + 1).reshape(4, hidden)
    out = _scatter_image_features(torch.zeros(5, hidden), input_ids, feats, reqs, IMG)
    assert torch.equal(out[0], feats[0]) and torch.equal(out[1], feats[1])  # req A
    assert torch.equal(out[3], feats[2]) and torch.equal(out[4], feats[3])  # req B
    assert torch.all(out[2] == 0)


if __name__ == "__main__":
    test_scatter_is_scoped_per_request()
    test_scatter_multiple_image_requests_in_order()
    print("ok")
