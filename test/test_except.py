#!/usr/bin/env python

from pytest import mark, raises
from msgpack import packb, unpackb, Unpacker, FormatError, StackError, OutOfData

import datetime
import sys


class DummyException(Exception):
    pass


def test_raise_on_find_unsupported_value():
    with raises(TypeError):
        packb(datetime.datetime.now())


def test_raise_from_object_hook():
    def hook(obj):
        raise DummyException

    raises(DummyException, unpackb, packb({}), object_hook=hook)
    raises(DummyException, unpackb, packb({"fizz": "buzz"}), object_hook=hook)
    raises(DummyException, unpackb, packb({"fizz": "buzz"}), object_pairs_hook=hook)
    raises(DummyException, unpackb, packb({"fizz": {"buzz": "spam"}}), object_hook=hook)
    raises(
        DummyException,
        unpackb,
        packb({"fizz": {"buzz": "spam"}}),
        object_pairs_hook=hook,
    )

    up = Unpacker(object_hook=hook)

    def up_unpack(x):
        up.feed(x)
        return up.unpack()

    raises(DummyException, up_unpack, packb({}))
    raises(DummyException, up_unpack, packb({"fizz": "buzz"}))
    raises(DummyException, up_unpack, packb({"fizz": "buzz"}))
    raises(DummyException, up_unpack, packb({"fizz": {"buzz": "spam"}}))
    raises(
        DummyException,
        up_unpack,
        packb({"fizz": {"buzz": "spam"}}),
    )


def test_invalidvalue():
    incomplete = b"\xd9\x97#DL_"  # raw8 - length=0x97
    with raises(ValueError):
        unpackb(incomplete)

    with raises(OutOfData):
        unpacker = Unpacker()
        unpacker.feed(incomplete)
        unpacker.unpack()

    with raises(FormatError):
        unpackb(b"\xc1")  # (undefined tag)

    with raises(FormatError):
        unpackb(b"\x91\xc1")  # fixarray(len=1) [ (undefined tag) ]

    with raises(StackError):
        unpackb(b"\x91" * 3000)  # nested fixarray(len=1)


def test_strict_map_key():
    valid = {"unicode": 1, b"bytes": 2}
    packed = packb(valid, use_bin_type=True)
    assert valid == unpackb(packed, raw=False, strict_map_key=True)

    invalid = {42: 1}
    packed = packb(invalid, use_bin_type=True)
    with raises(ValueError):
        unpackb(packed, raw=False, strict_map_key=True)


def test_unpacker_should_not_crash_after_exception():
    up = Unpacker()  # default: strict_map_key=True
    up.feed(b"\x83\x73\xc4\x00")  # fixmap(3): int key (rejected) + empty bin8
    try:
        up.unpack()  # ValueError: int is not allowed for map key ...
    except Exception:
        pass
    up.skip()  # SIGSEGV (resumes from a corrupt parser context)


def _raise_once():
    raised = []

    def hook(obj):
        if not raised:
            raised.append(True)
            raise DummyException
        return obj

    return hook


def test_unpacker_resumes_after_object_hook_exception():
    # The hook fails on the inner map after its key/value were stored.
    expected = {"fizz": {"buzz": "spam"}}
    packed = packb(expected)
    up = Unpacker(object_hook=_raise_once())
    up.feed(packed)
    with raises(DummyException):
        up.unpack()
    up.feed(packed)
    assert list(up)[-1] == expected


def test_unpacker_resumes_after_list_hook_exception():
    # The hook fails on the full inner list; resuming the stale context
    # would store one more item past its end.
    expected = [[1, 2], [3]]
    packed = packb(expected)
    up = Unpacker(list_hook=_raise_once())
    up.feed(packed)
    with raises(DummyException):
        up.unpack()
    up.feed(packed)
    assert list(up)[-1] == expected


@mark.skipif(
    not hasattr(sys, "getrefcount"),
    reason="sys.getrefcount() is needed to pass this test",
)
@mark.parametrize(
    "invalid",
    [
        b"\x91\x91\x91\xc1",  # nested fixarrays, then an undefined tag
        b"\x91\x81\x90\xc1",  # fixmap with an empty fixarray key, then an undefined tag
    ],
)
def test_unpacker_skip_error_keeps_refcounts(invalid):
    up = Unpacker()
    up.feed(packb([[1], {"a": [2]}]))
    unpacked = up.unpack()
    d = unpacked[1]
    lst = d["a"]
    d_refcnt = sys.getrefcount(d)
    lst_refcnt = sys.getrefcount(lst)

    # Skipping must not release objects left over from the previous unpack().
    up.feed(invalid)
    with raises(FormatError):
        up.skip()
    assert sys.getrefcount(d) == d_refcnt
    assert sys.getrefcount(lst) == lst_refcnt
    assert unpacked == [[1], {"a": [2]}]


def test_unpacker_skip_error_after_partial_unpack():
    up = Unpacker()
    up.feed(b"\x82\x91")  # fixmap(2) whose first key is an unfinished array
    with raises(OutOfData):
        up.unpack()
    up.feed(b"\x01\x01\x02\x81\x03\xc1")
    with raises(FormatError):
        up.skip()
