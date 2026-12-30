"""The decoder of compose-long-seed42.yaml in MLX.

Follows waldo's model (reference/waldo_model.py, Apache-2.0) closely: the same
modules, built and initialized in the same order, so the same seed should draw
the same initial weights. The block stack is a plain list (DecoderLM.layers) run
by DecoderLM.blocks, which later experiments can re-arrange.
"""
import math

import mlx.core as mx
import mlx.nn as nn

from data import VOCABULARY_SIZE

HIDDEN = 384
INTERMEDIATE = 1024
LAYERS = 6
HEADS = 6
DROPOUT = 0.2


class Attention(nn.Module):
    def __init__(self, hidden, heads):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=10000)

    def __call__(self, value):
        batch, length, _ = value.shape

        def split(projected):
            return projected.reshape(batch, length, self.heads, self.head_dim).transpose(0, 2, 1, 3)

        query = self.rope(split(self.q_proj(value)))
        key = self.rope(split(self.k_proj(value)))
        attended = mx.fast.scaled_dot_product_attention(
            query, key, split(self.v_proj(value)), scale=self.head_dim ** -0.5, mask="causal")
        return self.o_proj(attended.transpose(0, 2, 1, 3).reshape(batch, length, -1))


class FeedForward(nn.Module):
    def __init__(self, hidden, intermediate):
        super().__init__()
        self.gate = nn.Linear(hidden, intermediate, bias=False)
        self.up = nn.Linear(hidden, intermediate, bias=False)
        self.down = nn.Linear(intermediate, hidden, bias=False)

    def __call__(self, value):
        return self.down(nn.silu(self.gate(value)) * self.up(value))


class DecoderBlock(nn.Module):
    def __init__(self, hidden, intermediate, heads, dropout):
        super().__init__()
        self.attention_norm = nn.RMSNorm(hidden, eps=1e-5)
        self.attention = Attention(hidden, heads)
        self.ffn_norm = nn.RMSNorm(hidden, eps=1e-5)
        self.feed_forward = FeedForward(hidden, intermediate)
        self.residual_dropout = nn.Dropout(dropout)

    def __call__(self, value):
        value = value + self.residual_dropout(self.attention(self.attention_norm(value)))
        return value + self.residual_dropout(self.feed_forward(self.ffn_norm(value)))


class DecoderLM(nn.Module):
    """Tied embeddings, pre-norm blocks, final RMSNorm, depth-scaled initialization."""

    def __init__(self, order=tuple(range(LAYERS))):
        super().__init__()
        self.order = tuple(order)
        self.embedding = nn.Embedding(VOCABULARY_SIZE, HIDDEN)
        self.layers = [DecoderBlock(HIDDEN, INTERMEDIATE, HEADS, DROPOUT) for _ in range(LAYERS)]
        self.norm = nn.RMSNorm(HIDDEN, eps=1e-5)

    def initialize(self):
        normal = nn.init.normal(mean=0.0, std=0.02)
        self.embedding.weight = normal(self.embedding.weight)
        for layer in self.layers:
            attention, feed_forward = layer.attention, layer.feed_forward
            for projection in (attention.q_proj, attention.k_proj, attention.v_proj, attention.o_proj,
                               feed_forward.gate, feed_forward.up, feed_forward.down):
                projection.weight = normal(projection.weight)
        # The outputs that add to the residual stream are drawn again, smaller.
        residual = nn.init.normal(mean=0.0, std=0.02 / math.sqrt(2 * len(self.layers)))
        for layer in self.layers:
            layer.attention.o_proj.weight = residual(layer.attention.o_proj.weight)
            layer.feed_forward.down.weight = residual(layer.feed_forward.down.weight)

    def blocks(self, value):
        for index in self.order:
            value = self.layers[index](value)
        return value

    def __call__(self, tokens):
        value = self.blocks(self.embedding(tokens))
        return self.embedding.as_linear(self.norm(value))
