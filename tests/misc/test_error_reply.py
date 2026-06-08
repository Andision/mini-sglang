"""
Rejected-request error reply: the new `error` field round-trips through the
serializer, and the detokenizer skips the sentinel token of an error message
(never feeding -1 to batch_decode) while still cleaning up its per-uid state.
"""

from __future__ import annotations

from minisgl.message import DetokenizeMsg
from minisgl.message.frontend import UserReply
from minisgl.message.utils import deserialize_type, serialize_type
from minisgl.tokenizer.detokenize import DetokenizeManager
from minisgl.utils import call_if_main


@call_if_main()
def test_error_field_round_trips():
    msg = DetokenizeMsg(uid=7, next_token=-1, finished=True, error="prompt too long")
    back = deserialize_type({"DetokenizeMsg": DetokenizeMsg}, serialize_type(msg))
    assert back.error == "prompt too long" and back.finished and back.uid == 7

    reply = UserReply(uid=7, incremental_output="", finished=True, error="prompt too long")
    back2 = deserialize_type({"UserReply": UserReply}, serialize_type(reply))
    assert back2.error == "prompt too long"

    # a normal message still has error=None after a round-trip
    normal = deserialize_type(
        {"DetokenizeMsg": DetokenizeMsg},
        serialize_type(DetokenizeMsg(uid=1, next_token=42, finished=False)),
    )
    assert normal.error is None and normal.next_token == 42


class _FakeTokenizer:
    eos_token_id = 2

    def batch_decode(self, ids_list):
        # would raise/garble on a -1 token; the detokenizer must never pass it here
        return ["".join(chr(97 + i) for i in ids) for ids in ids_list]


@call_if_main()
def test_detokenize_skips_error_sentinel():
    dm = DetokenizeManager(_FakeTokenizer())
    out = dm.detokenize([DetokenizeMsg(uid=5, next_token=-1, finished=True, error="too long")])
    assert out == [""]  # no text emitted for an error message
    assert 5 not in dm.decode_map  # per-uid decode state cleaned up on finished

    # sanity: a normal token still decodes and is retained until finished
    dm2 = DetokenizeManager(_FakeTokenizer())
    out2 = dm2.detokenize([DetokenizeMsg(uid=6, next_token=0, finished=False)])
    assert out2 == ["a"] and 6 in dm2.decode_map
