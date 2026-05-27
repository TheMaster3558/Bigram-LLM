from typing import Any

import torch
from torch import nn, Tensor
import torch.nn.functional as F


class BigramLanguageModel(nn.Module):
    """
    B = batch size
    T = sequence length (time)
    V = vocab_size
    C = n_embd (embedding dimension)
    """

    def __init__(self, vocab_size: int, block_size: int, n_embd: int) -> None:
        super().__init__()

        V = vocab_size
        C = n_embd
        T_max = block_size

        # (V → C) embedding lookup table
        # input:  (B, T)
        # output: (B, T, C)
        self.token_embedding_table = nn.Embedding(V, C)

        # (T_max → C) positional embedding table
        # input:  (T)
        # output: (T, C)
        self.position_embedding_table = nn.Embedding(T_max, C)

        # (C → V) projection to vocab logits
        # input:  (B, T, C)
        # output: (B, T, V)
        self.lm_head = nn.Linear(C, V)

    def forward(
        self,
        idx: torch.Tensor,  # (B, T)
        targets: torch.Tensor | None = None  # (B, T)
    ) -> tuple[Any, Tensor | None]:

        B, T = idx.shape
        V = self.lm_head.out_features
        C = self.token_embedding_table.embedding_dim

        # token embedding: (B, T, C)
        tok_emb = self.token_embedding_table(idx)

        # position embedding: (T, C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))

        # broadcast + combine → (B, T, C)
        x = tok_emb + pos_emb

        # logits: (B, T, V)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            # flatten:
            # (B, T, V) → (B*T, V)
            logits_flat = logits.view(B * T, V)

            # (B, T) → (B*T)
            targets_flat = targets.view(B * T)

            loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss

    def generate(self, idx: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        # idx: (B, T)

        for _ in range(max_new_tokens):

            # (B, T, V)
            logits, _ = self(idx)

            # last timestep: (B, V)
            logits = logits[:, -1, :]

            # probs over V
            probs = F.softmax(logits, dim=-1)

            # sample: (B, 1)
            idx_next = torch.multinomial(probs, num_samples=1)

            # concatenate → (B, T+1)
            idx = torch.cat((idx, idx_next), dim=1)

        return idx