"""
Test that CacheManager bypasses the prefix cache for reqs with
``disable_prefix_cache=True`` (e.g. multimodal requests, whose image-placeholder
ids would otherwise collide in the radix tree): no match, no insert, and correct
page-free behavior across the finished=False / finished=True calls.
"""

from __future__ import annotations

import minisgl.core as core
import pytest
import torch
from minisgl.core import Req, SamplingParams
from minisgl.scheduler.cache import CacheManager
from minisgl.scheduler.utils import PendingReq


@pytest.fixture(autouse=True)
def reset_global_ctx():
    old_ctx = core._GLOBAL_CTX
    core._GLOBAL_CTX = None
    yield
    core._GLOBAL_CTX = old_ctx


def _make_cache_manager(num_pages: int, page_size: int, page_table=None) -> CacheManager:
    if page_table is None:
        page_table = torch.empty((1,))
    core.set_global_ctx(core.Context(page_size=page_size))
    return CacheManager(num_pages, page_size, page_table, type="radix")


def _empty_handle(cm: CacheManager):
    """The cached_len == 0 root handle, exactly what match_req returns for bypass."""
    return cm.prefix_cache.match_prefix(torch.empty(0, dtype=torch.int32)).cuda_handle


def test_match_req_bypass_skips_inserted_prefix():
    """A bypass req never matches, even with an identical sequence already cached."""
    cm = _make_cache_manager(num_pages=16, page_size=1)

    ids = torch.arange(8, dtype=torch.int32)
    cm.prefix_cache.insert_prefix(ids, torch.arange(8, dtype=torch.int32))

    # The actual claim: a bypass req matches an empty prefix (cached_len == 0),
    # so it can never collide with the cached sequence. This path walks no nodes
    # and so does not need the radix compare kernel.
    bypass = PendingReq(
        uid=2,
        input_ids=ids.clone(),
        sampling_params=SamplingParams(),
        disable_prefix_cache=True,
    )
    assert cm.match_req(bypass).cuda_handle.cached_len == 0

    # Sanity baseline: the same tokens DO match for a normal req. This needs the
    # radix compare kernel; skip it where the kernel isn't built (e.g. CPU-only
    # dev boxes) — it is exercised on the GPU box.
    normal = PendingReq(uid=1, input_ids=ids.clone(), sampling_params=SamplingParams())
    try:
        matched = cm.match_req(normal).cuda_handle.cached_len
    except Exception as exc:  # noqa: BLE001 - kernel unavailable in this env
        pytest.skip(f"radix compare kernel unavailable: {exc}")
    assert matched > 0


def _make_bypass_req(cm: CacheManager, cached_len: int, table_idx: int = 0) -> Req:
    # input_ids must be strictly longer than cached_len (Req.__post_init__).
    return Req(
        input_ids=torch.arange(cached_len + 1, dtype=torch.int32),
        table_idx=table_idx,
        cached_len=cached_len,
        output_len=1,
        uid=7,
        sampling_params=SamplingParams(),
        cache_handle=_empty_handle(cm),
        disable_prefix_cache=True,
    )


def test_cache_req_bypass_free_ranges():
    """finished=False frees nothing (still decoding); finished=True frees all pages."""
    page_size = 1
    cached_len = 4
    page_table = torch.zeros((2, 32), dtype=torch.int32)
    cm = _make_cache_manager(num_pages=16, page_size=page_size, page_table=page_table)

    allocated = cm._allocate(cached_len)  # leaves the free list
    free_after_alloc = len(cm.free_slots)
    page_table[0, :cached_len] = allocated

    req = _make_bypass_req(cm, cached_len)

    # Post-prefill: the req keeps decoding from these pages -> free nothing, and
    # the bypass must never insert into the radix tree.
    cm.cache_req(req, finished=False)
    assert len(cm.free_slots) == free_after_alloc
    assert cm.prefix_cache.size_info.total_size == 0

    # Final free: all of the req's private pages return to the free list.
    cm.cache_req(req, finished=True)
    assert set(allocated.tolist()).issubset(set(cm.free_slots.tolist()))
    assert len(cm.free_slots) == free_after_alloc + cached_len
    assert cm.prefix_cache.size_info.total_size == 0


if __name__ == "__main__":
    pytest.main([__file__])
