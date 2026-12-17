"""Memory-efficient FP32 softmax for Celerity inference.

Preserves the original QK and attention-value matrix multiplications,
attention scaling, causal mask, ALiBi bias and BF16 model precision.

Processes one attention head at a time during softmax, avoiding a
full FP32 attention tensor spanning every attention head.

Only modifies the loaded model instance. Neither Hugging Face
checkpoint files nor cached modeling code are changed.
"""

import inspect
import textwrap
from types import MethodType

from attention_skip import get_attention_layers


IMPLEMENTATION = "fp32_per_head_inplace_v1"

ORIGINAL_SOFTMAX = (
    "attn_weights = nn.functional.softmax("
    "attn_weights, dim=-1, dtype=torch.float32)"
    ".to(query_states.dtype)"
)

CHUNKED_SOFTMAX = """\
if (
    self.training
    or torch.is_grad_enabled()
    or output_attentions
    or use_cache
    or past_key_value is not None
):
    raise RuntimeError(
        "Chunked softmax requires inference without KV caching "
        "or returned attention weights"
    )

if attn_weights.dtype != query_states.dtype:
    raise RuntimeError("Unexpected attention tensor dtype")

for head in range(attn_weights.shape[1]):
    block = attn_weights[:, head:head+1, :, :]
    block.copy_(
        nn.functional.softmax(
            block, dim=-1, dtype=torch.float32
        ).to(query_states.dtype)
    )
    del block
"""


def build_chunked_forward(attention_class):
    """Construct a modified forward from the pinned model implementation."""

    if attention_class.__name__ != "CelerityAttention":
        raise RuntimeError(
            f"Unsupported attention class: {attention_class.__name__}"
        )

    original = attention_class.forward
    source = textwrap.dedent(inspect.getsource(original))

    marker = "    " + ORIGINAL_SOFTMAX

    if source.count(marker) != 1:
        raise RuntimeError(
            "Expected exactly one original Celerity softmax operation"
        )

    replacement = textwrap.indent(
        CHUNKED_SOFTMAX.rstrip(), "    "
    )

    patched = source.replace(marker, replacement)

    namespace = dict(original.__globals__)

    exec(
        compile(
            patched,
            "<celerity_chunked_softmax>",
            "exec",
        ),
        namespace,
    )

    return namespace["forward"]


def enable_chunked_softmax(model):
    """Enable chunked softmax on this model instance only."""

    if model.training:
        raise RuntimeError("Model must be in evaluation mode")

    layers = get_attention_layers(model)
    compiled = {}
    targets = []

    # Validate all layers before changing any of them.
    for layer in layers:
        attention = getattr(layer, "attn", None)
        if attention is None:
            attention = getattr(layer, "self_attn", None)

        if attention is None:
            raise RuntimeError("Cannot locate attention module")

        cls = type(attention)

        if cls not in compiled:
            compiled[cls] = build_chunked_forward(cls)

        targets.append((attention, compiled[cls]))

    for attention, forward in targets:
        attention.forward = MethodType(forward, attention)

    return len(targets)
