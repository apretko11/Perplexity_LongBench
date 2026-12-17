import unittest
from types import SimpleNamespace

import torch
import torch.nn as nn

from celerity_chunked_softmax import enable_chunked_softmax


class CelerityAttention(nn.Module):
    """Minimal stand-in for the original attention implementation."""

    def forward(
        self,
        hidden_states,
        output_attentions=False,
        use_cache=False,
        past_key_value=None,
    ):
        query_states = hidden_states
        attn_weights = hidden_states.clone()

        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)

        return attn_weights


class ChunkedSoftmaxTests(unittest.TestCase):

    def make_model(self, attention):
        return SimpleNamespace(
            training=False,
            model=SimpleNamespace(
                layers=[
                    SimpleNamespace(self_attn=attention)
                ]
            ),
        )

    def test_exact_equality(self):
        attention = CelerityAttention().eval()
        model = self.make_model(attention)

        torch.manual_seed(42)
        x = torch.randn(
            1, 4, 32, 32,
            dtype=torch.bfloat16,
        )

        with torch.no_grad():
            expected = attention(x)

            self.assertEqual(enable_chunked_softmax(model), 1)

            actual = attention(x)

        self.assertTrue(torch.equal(expected, actual))

    def test_original_class_unchanged(self):
        original = CelerityAttention.forward

        attention = CelerityAttention().eval()
        enable_chunked_softmax(self.make_model(attention))

        self.assertIs(CelerityAttention.forward, original)
        self.assertIsNot(attention.forward.__func__, original)

    def test_reject_training(self):
        attention = CelerityAttention().eval()
        model = self.make_model(attention)
        model.training = True

        with self.assertRaises(RuntimeError):
            enable_chunked_softmax(model)


if __name__ == "__main__":
    unittest.main()
