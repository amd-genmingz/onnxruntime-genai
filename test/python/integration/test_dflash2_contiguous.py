# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Opt-in GPU smoke test for a contiguous-KV DFlash2 model."""

import json
from pathlib import Path

import numpy as np
import onnxruntime_genai as og
import pytest


@pytest.fixture(scope="module")
def contiguous_model(pytestconfig):
    model_dir = pytestconfig.getoption("--dflash2-contiguous-model")
    if model_dir is None:
        pytest.skip("Pass --dflash2-contiguous-model to test a contiguous-KV DFlash2 model")
    if not (Path(model_dir) / "genai_config.json").is_file():
        pytest.skip(f"Contiguous-KV DFlash2 model is unavailable at {model_dir}")
    return model_dir


def test_dflash2_contiguous_model(contiguous_model):
    tokenizer = og.Tokenizer(contiguous_model)
    messages = json.dumps([{"role": "user", "content": "How long does a ball take to fall 10 meters?"}])
    prompt = tokenizer.apply_chat_template(messages=messages, add_generation_prompt=True)
    ids = np.asarray(tokenizer.encode(prompt), dtype=np.int32)
    max_length = len(ids) + 32
    config = json.loads((Path(contiguous_model) / "genai_config.json").read_text())
    draft_tokens = config["model"]["dflash2"]["num_draft_tokens"]
    generator = og.DFlash2Generator(contiguous_model, max_length)

    def run(drafts):
        generator.reset(drafts)
        generator.append_tokens(ids)
        for i in range(32):
            if generator.is_done():
                break
            generator.generate_next_token()
            seq = generator.get_sequence()
            assert len(seq) == len(ids) + i + 1
            np.testing.assert_array_equal(seq[: len(ids)], ids)
        assert generator.is_done()
        return generator.get_sequence().copy(), generator.get_stats()

    plain, no_speculation = run(0)
    first, spec = run(draft_tokens)
    assert first[len(ids)] == plain[len(ids)]
    assert no_speculation["draft_forward_passes"] == 0
    assert spec["draft_forward_passes"] > 0
    assert 0 <= spec["draft_tokens_accepted"] <= spec["draft_tokens_evaluated"] <= spec["draft_tokens_proposed"]

    again, _ = run(0)
    np.testing.assert_array_equal(again, plain)
