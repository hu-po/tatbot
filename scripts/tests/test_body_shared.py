"""Shared body boundary regressions; synthetic bytes, no model runtime required."""
from __future__ import annotations

import pytest
from tatbot_contracts.canonical import ContractError, canonical_bytes, parse_json


@pytest.mark.parametrize("data,code", [
    (b'{"key":1,"key":2}', "duplicate_key"),
    (b'{"n":-0.0}', "negative_zero"),
    (b'{"n":-0}', "negative_zero"),   # json.loads read it as the int 0, a browser as -0 (schema.ts refuses it)
    (b'{"n":9007199254740992}', "unsafe_integer"),
    (b'{"n":NaN}', "non_finite"),
    (b'{"s":"\\ud800"}', "invalid_json"),
])
def test_strict_json(data, code):
    with pytest.raises(ContractError) as caught:
        parse_json(data)
    assert caught.value.code == code


def test_canonical_bytes_remain_browser_compatible():
    value = {"\ue000": 1, "\U00010000": [1.0, 1e-7, 1e-6, 1e20, 1e21]}
    assert canonical_bytes(value) == '{"𐀀":[1,1e-7,0.000001,100000000000000000000,1e+21],"":1}'.encode()
