"""Regression pins: the low-severity items that proved real defects."""
from types import SimpleNamespace as NS

import pytest

from llmkit.providers.onnx.provider import OnnxProvider
from llmkit.errors import LLMKitConfigurationError


# -- the shape-mismatch message must name the FED tensor ------

def test_tensor_contract_error_names_the_checked_input_not_the_last():
    sess = NS(get_inputs=lambda: [NS(name="a", shape=[None, 7]),
                                  NS(name="b", shape=[None, 5])],
              get_outputs=lambda: [])
    io = {"input": {"tensor": {"names": ["a", "b"], "shape": [None, 5]}}}
    p = OnnxProvider.__new__(OnnxProvider)
    # tensor-io contract violations are a broken
    # install -> LLMKitConfigurationError (typed).
    with pytest.raises(LLMKitConfigurationError) as e:
        p._validate_tensor_contract("m", sess, io)
    msg = str(e.value)
    assert "'a'" in msg and "declares 7" in msg
    assert "'b'" not in msg
