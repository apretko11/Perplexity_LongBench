#!/usr/bin/env python3
"""Inference-time attention skipping for converted Celerity HF models."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


def get_attention_layers(model: Any):
    """Return the model's ordered transformer blocks.

    Converted Celerity models expose LLaMA-compatible aliases:
        model.model.layers

    Their native structure is:
        model.transformer.h

    Support both explicitly so this experiment does not depend on
    the alias implementation.
    """
    if (
        hasattr(model, "model")
        and hasattr(model.model, "layers")
    ):
        layers = model.model.layers

    elif (
        hasattr(model, "transformer")
        and hasattr(model.transformer, "h")
    ):
        layers = model.transformer.h

    else:
        raise AttributeError(
            "Could not locate transformer layers at either "
            "model.model.layers or model.transformer.h"
        )

    if len(layers) == 0:
        raise ValueError("Model contains zero transformer layers")

    return layers


class ZeroAttention(nn.Module):
    """Replace a Celerity self-attention module with a zero-output module.

    No Q/K/V projections, attention-score computation, softmax, value
    aggregation, or attention output projection are executed.

    CelerityAttention returns:
        (attn_output, past_key_value)

    and, if output_attentions=True:
        (attn_output, past_key_value, attn_weights)

    We preserve that return contract while leaving the cache unchanged.
    """

    def forward(
        self,
        hidden_states,
        past_key_value=None,
        use_cache=False,
        output_attentions=False,
        **kwargs,
    ):
        del use_cache, kwargs

        zeros = torch.zeros_like(hidden_states)

        # CelerityDecoderLayer always expects:
        #   hidden_states, self_attn_weights, present_key_value
        #
        # Attention is skipped entirely, so there are no attention weights.
        # Preserve the incoming cache object in the third position.
        return zeros, None, past_key_value


def skip_last_attentions(model: Any, num_skipped: int) -> list[int]:
    """Replace attention in the final `num_skipped` transformer blocks.

    Returns the zero-based indices of the affected layers.
    """
    if type(num_skipped) is not int:
        raise TypeError(
            f"num_skipped must be an int, got {type(num_skipped).__name__}"
        )

    layers = get_attention_layers(model)
    num_layers = len(layers)

    if not 0 <= num_skipped <= num_layers:
        raise ValueError(
            f"num_skipped must be between 0 and {num_layers}, "
            f"got {num_skipped}"
        )

    skipped_indices = list(
        range(num_layers - num_skipped, num_layers)
    )

    for layer_idx in skipped_indices:
        layer = layers[layer_idx]

        # Celerity stores the actual attention module as `attn`.
        # Prefer the native field so aliases such as `self_attn`
        # cannot leave the original module in place.
        if hasattr(layer, "attn"):
            layer.attn = ZeroAttention()

        # Fall back to architectures that genuinely store the
        # attention module under the LLaMA-style `self_attn` name.
        elif hasattr(layer, "self_attn"):
            layer.self_attn = ZeroAttention()

        else:
            raise AttributeError(
                f"Layer {layer_idx} exposes neither "
                "attn nor self_attn"
            )

    return skipped_indices
