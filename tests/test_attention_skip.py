import unittest

import torch
import torch.nn as nn

from attention_skip import (
    ZeroAttention,
    get_attention_layers,
    skip_last_attentions,
)


class DummyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.Linear(4, 4)

    @property
    def self_attn(self):
        return self.attn

    @self_attn.setter
    def self_attn(self, module):
        self.attn = module


class DummyInner(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.layers = nn.ModuleList(
            [DummyBlock() for _ in range(n)]
        )


class DummyModel(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.model = DummyInner(n)


class AttentionSkipTests(unittest.TestCase):

    def test_zero_attention_contract(self):
        module = ZeroAttention()

        x = torch.randn(2, 5, 4)
        cache = object()

        out = module(
            x,
            past_key_value=cache,
            output_attentions=False,
        )

        self.assertEqual(len(out), 3)
        self.assertTrue(torch.equal(out[0], torch.zeros_like(x)))
        self.assertIsNone(out[1])
        self.assertIs(out[2], cache)

        out_with_attention = module(
            x,
            past_key_value=cache,
            output_attentions=True,
        )

        self.assertEqual(len(out_with_attention), 3)
        self.assertTrue(
            torch.equal(
                out_with_attention[0],
                torch.zeros_like(x),
            )
        )
        self.assertIsNone(out_with_attention[1])
        self.assertIs(out_with_attention[2], cache)

    def test_skip_last_two(self):
        model = DummyModel(5)

        skipped = skip_last_attentions(
            model,
            2,
        )

        self.assertEqual(skipped, [3, 4])

        layers = get_attention_layers(model)

        for i in range(3):
            self.assertNotIsInstance(
                layers[i].self_attn,
                ZeroAttention,
            )

        for i in (3, 4):
            self.assertIsInstance(
                layers[i].self_attn,
                ZeroAttention,
            )

    def test_skip_zero(self):
        model = DummyModel(4)

        skipped = skip_last_attentions(
            model,
            0,
        )

        self.assertEqual(skipped, [])

    def test_invalid_skip_count(self):
        model = DummyModel(3)

        with self.assertRaises(ValueError):
            skip_last_attentions(model, 4)


if __name__ == "__main__":
    unittest.main()
