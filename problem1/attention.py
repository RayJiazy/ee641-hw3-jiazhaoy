"""
Attention mechanisms for sequence-to-sequence modeling.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Compute scaled dot-product attention.

    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V

    Args:
        Q: [batch, ..., seq_len_q, d_k]
        K: [batch, ..., seq_len_k, d_k]
        V: [batch, ..., seq_len_v, d_k] (通常 seq_len_v == seq_len_k)
        mask: 可选，[batch, ..., seq_len_q, seq_len_k]，1=保留，0=遮挡

    Returns:
        output: [batch, ..., seq_len_q, d_k]
        attention_weights: [batch, ..., seq_len_q, seq_len_k]
    """
    d_k = Q.size(-1)

    # 1) scores = QK^T / sqrt(d_k)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

    # 2) apply mask
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))

    # 3) softmax
    attn = F.softmax(scores, dim=-1)

    # 4) multiply V
    output = torch.matmul(attn, V)

    return output, attn


class MultiHeadAttention(nn.Module):
    """
    Multi-head attention mechanism.
    Splits d_model into num_heads, applies attention in parallel,
    then concatenates and projects the results.
    """

    def __init__(self, d_model, num_heads):
        """
        Initialize multi-head attention.

        Args:
            d_model: Model dimension (must be divisible by num_heads)
            num_heads: Number of attention heads
        """
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model, bias=True)
        self.W_k = nn.Linear(d_model, d_model, bias=True)
        self.W_v = nn.Linear(d_model, d_model, bias=True)

        # Linear projection
        self.W_o = nn.Linear(d_model, d_model, bias=True)

    def split_heads(self, x):
        """
        Split tensor into multiple heads.

        Args:
            x: [batch, seq_len, d_model]

        Returns:
            [batch, num_heads, seq_len, d_k]
        """
        batch_size, seq_len, _ = x.size()
        x = x.view(batch_size, seq_len, self.num_heads, self.d_k)
        x = x.transpose(1, 2)  # -> [batch, num_heads, seq_len, d_k]
        return x

    def combine_heads(self, x):
        """
        Combine multiple heads back into single tensor.

        Args:
            x: [batch, num_heads, seq_len, d_k]

        Returns:
            [batch, seq_len, d_model]
        """
        batch_size, _, seq_len, _ = x.size()
        x = x.transpose(1, 2).contiguous()  # [batch, seq_len, num_heads, d_k]
        x = x.view(batch_size, seq_len, self.d_model)
        return x

    def forward(self, query, key, value, mask=None):
        """
        Forward pass of multi-head attention.

        Args:
            query: [batch, seq_len_q, d_model]
            key:   [batch, seq_len_k, d_model]
            value: [batch, seq_len_v, d_model]
            mask: Optional attention mask
        Returns:
            output: [batch, seq_len_q, d_model]
            attention_weights: [batch, num_heads, seq_len_q, seq_len_k]
        """
        B = query.size(0)

        Q = self.W_q(query)  # [B, Lq, d_model]
        K = self.W_k(key)    # [B, Lk, d_model]
        V = self.W_v(value)  # [B, Lv, d_model]

        Qh = self.split_heads(Q)  # [B, H, Lq, d_k]
        Kh = self.split_heads(K)  # [B, H, Lk, d_k]
        Vh = self.split_heads(V)  # [B, H, Lv, d_k]

        attn_mask = None
        if mask is not None:
            if mask.dim() == 3:
                attn_mask = mask.unsqueeze(1)
            else:
                attn_mask = mask

        context, attn = scaled_dot_product_attention(Qh, Kh, Vh, mask=attn_mask)
        # context: [B, H, Lq, d_k]  attn: [B, H, Lq, Lk]

        out = self.combine_heads(context)  # [B, Lq, d_model]

        out = self.W_o(out)  # [B, Lq, d_model]

        return out, attn


def create_causal_mask(seq_len, device=None):
    """
    Create causal mask to prevent attending to future positions.

    Args:
        seq_len: Sequence length
        device: Device to create tensor on

    Returns:
        Mask tensor [1, 1, seq_len, seq_len] lower triangular matrix
    """
    # Lower triangular matrix
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
    return mask.unsqueeze(0).unsqueeze(0)