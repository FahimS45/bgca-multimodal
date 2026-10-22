"""Gated cross-attention block used in both directions of BGCA."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedCrossAttention(nn.Module):

    def __init__(self, query_dim, context_dim, hidden_dim, dropout=0.0, gate_bias=1.0):
        super().__init__()
        self.scale = hidden_dim ** -0.5
        self.W_q = nn.Linear(query_dim, hidden_dim)                # W_Q
        self.W_k = nn.Linear(context_dim, hidden_dim)              # W_K
        self.W_v = nn.Linear(context_dim, hidden_dim)              # W_V
        self.W_q_prime = nn.Linear(query_dim, hidden_dim)          # W_q'
        self.W_g = nn.Linear(query_dim + hidden_dim, hidden_dim)   # W_g
        nn.init.constant_(self.W_g.bias, gate_bias)
        self.attn_drop = nn.Dropout(dropout)

    def forward(self, query, context, context_mask=None):
        # query: [B, Nq, Dq]  context: [B, Nc, Dc]  context_mask: [B, Nc] (1 = token, 0 = pad)
        Q = self.W_q(query)
        K = self.W_k(context)
        V = self.W_v(context)

        scores = torch.matmul(Q, K.transpose(1, 2)) * self.scale       # [B, Nq, Nc]
        if context_mask is not None:
            scores = scores.masked_fill(context_mask[:, None, :] == 0, float("-inf"))
        alpha = F.softmax(scores, dim=-1)                               
        attended = torch.matmul(self.attn_drop(alpha), V)               

        z = torch.sigmoid(self.W_g(torch.cat([query, attended], dim=-1)))  
        y = z * self.W_q_prime(query) + (1 - z) * attended                 
        return y, alpha, z