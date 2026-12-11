# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""CPU regression and opt-in real-model test for contiguous-KV DFlash2."""

import json
from pathlib import Path

import numpy as np
import onnxruntime_genai as og
import pytest


def test_dflash2_contiguous_cpu(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto as T
    from onnx import helper as h

    def value(name, dtype, *shape):
        return h.make_tensor_value_info(name, dtype, shape)

    def save(name, nodes, inputs, outputs, constants=()):
        graph = h.make_graph(nodes, name, inputs, outputs, list(constants))
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=9)
        onnx.checker.check_model(model)
        onnx.save(model, tmp_path / (name + ".onnx"))

    tokens = value("tokens", T.INT64, 1, "rows")
    taps = value("taps", T.FLOAT, 1, "rows", 1)
    state = value("previous.0", T.FLOAT, 1, 1, 1)
    present = value("updated.0", T.FLOAT, 1, 1, 1)
    axis = h.make_tensor("axis", T.INT64, [1], [2])
    embed_nodes = [
        h.make_node("Cast", ["tokens"], ["float_tokens"], to=T.FLOAT),
        h.make_node("Unsqueeze", ["float_tokens", "axis"], ["taps"]),
    ]
    save("embed", embed_nodes, [tokens], [taps], [axis])
    save(
        "verify",
        [
            *embed_nodes,
            h.make_node("Add", ["tokens", "one"], ["choices"]),
            h.make_node("Identity", ["previous.0"], ["updated.0"]),
        ],
        [tokens, state],
        [value("choices", T.INT64, 1, "rows"), taps, present],
        [axis, h.make_tensor("one", T.INT64, [], [1])],
    )
    save("rollback", [h.make_node("Identity", ["previous.0"], ["updated.0"])], [state], [present])
    draft_inputs = [
        value("context", T.FLOAT, 1, "context_rows", 1),
        value("context_positions", T.INT64, 1, "context_rows"),
        value("block", T.FLOAT, 1, 3, 1),
        value("block_positions", T.INT64, 1, 3),
        value("anchor", T.INT64, 1, 1),
        *[value(f"old_{name}0", T.FLOAT, 1, 1, "past_rows", 1) for name in ("k", "v")],
    ]
    save(
        "draft",
        [
            h.make_node("Add", ["anchor", "offsets"], ["draft_choices"]),
            *[h.make_node("Identity", [f"old_{name}0"], [f"new_{name}0"]) for name in ("k", "v")],
        ],
        draft_inputs,
        [
            value("draft_choices", T.INT64, 1, 2),
            value("confidence", T.FLOAT, 1, 2),
            *[value(f"new_{name}0", T.FLOAT, 1, 1, "past_rows", 1) for name in ("k", "v")],
        ],
        [
            h.make_tensor("offsets", T.INT64, [2], [1, 3]),
            h.make_tensor("confidence", T.FLOAT, [1, 2], [1, 1]),
        ],
    )
    config = {
        "model": {
            "type": "decoder",
            "vocab_size": 32,
            "context_length": 16,
            "eos_token_id": 12,
            "pad_token_id": 0,
            "decoder": {
                "filename": "verify.onnx",
                "num_hidden_layers": 1,
                "inputs": {"input_ids": "tokens", "past_conv_names": "previous.%d"},
                "outputs": {"present_conv_names": "updated.%d"},
            },
            "embedding": {
                "filename": "embed.onnx",
                "inputs": {"input_ids": "tokens"},
                "outputs": {"inputs_embeds": "taps"},
            },
            "dflash2": {
                "filename": "draft.onnx",
                "num_hidden_layers": 1,
                "num_key_value_heads": 1,
                "head_size": 1,
                "block_size": 3,
                "num_draft_tokens": 2,
                "mask_token_id": 31,
                "contiguous": {
                    "verify_filename": "verify.onnx",
                    "rollback_filename": "rollback.onnx",
                    "max_cache_length": 16,
                    "prefill_chunk_size": 2,
                    "verify_outputs": {"next_tokens": "choices", "aux_hidden_states": "taps"},
                    "draft_inputs": {
                        "context_hidden_states": "context",
                        "context_position_ids": "context_positions",
                        "block_embeds": "block",
                        "block_position_ids": "block_positions",
                        "anchor_id": "anchor",
                        "past_key_names": "old_k%d",
                        "past_value_names": "old_v%d",
                    },
                    "draft_outputs": {
                        "token_ids": "draft_choices",
                        "confidence": "confidence",
                        "present_key_names": "new_k%d",
                        "present_value_names": "new_v%d",
                    },
                },
            },
        },
        "search": {"max_length": 13},
    }
    (tmp_path / "genai_config.json").write_text(json.dumps(config), encoding="utf-8")
    generator = og.DFlash2Generator(str(tmp_path), 13)
    for drafts in (0, 2, 0):
        generator.reset(drafts)
        generator.append_tokens(np.array([1, 2, 3], dtype=np.int32))
        for token in range(4, 13):
            assert not generator.is_done()
            generator.generate_next_token()
            np.testing.assert_array_equal(generator.get_sequence(), np.arange(1, token + 1))
        assert generator.is_done()
        stats = generator.get_stats()
        assert bool(stats["draft_forward_passes"]) == bool(drafts)
        assert bool(stats["target_reconciliation_forward_passes"]) == bool(drafts)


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
