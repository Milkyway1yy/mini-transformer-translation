"""Transformer and attentive GRU with a shared teacher-forcing interface."""

import math
import torch
from torch import nn
from torch.nn import functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        assert d % heads == 0
        self.heads = heads
        self.projections = nn.ModuleList([nn.Linear(d, d) for _ in range(4)])
        self.dropout = dropout

    def forward(self, q, k, v, blocked):
        b, t, d = q.shape
        q, k, v = [
            p(x).view(b, -1, self.heads, d // self.heads).transpose(1, 2)
            for p, x in zip(self.projections, (q, k, v))
        ]
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=~blocked,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.projections[3](y.transpose(1, 2).reshape(b, t, d))


class EncoderLayer(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.attn = MultiHeadAttention(d, heads, dropout)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        n = self.norm1(x)
        x = x + self.drop(self.attn(n, n, n, mask))
        return x + self.drop(self.ff(self.norm2(x)))


class DecoderLayer(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d, heads, dropout)
        self.cross = MultiHeadAttention(d, heads, dropout)
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(3)])
        self.drop = nn.Dropout(dropout)
        self.ff = nn.Sequential(
            nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d)
        )

    def forward(self, x, memory, tm, sm):
        n = self.norms[0](x)
        x = x + self.drop(self.self_attn(n, n, n, tm))
        x = x + self.drop(self.cross(self.norms[1](x), memory, memory, sm))
        return x + self.drop(self.ff(self.norms[2](x)))


class Transformer(nn.Module):
    def __init__(self, sv, tv, d=128, layers=2, heads=4, dropout=0.15, position=True):
        super().__init__()
        self.d = d
        self.position = position
        self.src = nn.Embedding(sv, d, padding_idx=0)
        self.tgt = nn.Embedding(tv, d, padding_idx=0)
        self.encoder = nn.ModuleList(
            [EncoderLayer(d, heads, dropout) for _ in range(layers)]
        )
        self.decoder = nn.ModuleList(
            [DecoderLayer(d, heads, dropout) for _ in range(layers)]
        )
        self.enc_norm = nn.LayerNorm(d)
        self.dec_norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(d, tv)
        for p in self.parameters():
            if p.ndim > 1:
                nn.init.xavier_uniform_(p)
        for table in [self.src, self.tgt]:
            nn.init.normal_(table.weight, std=d**-0.5)
            with torch.no_grad():
                table.weight[0].zero_()

    def embed(self, tokens, table):
        x = table(tokens) * math.sqrt(self.d)
        if self.position:
            pos = torch.arange(tokens.size(1), device=tokens.device)[:, None]
            freq = torch.exp(
                torch.arange(0, self.d, 2, device=tokens.device)
                * (-math.log(10000) / self.d)
            )
            pe = torch.zeros(tokens.size(1), self.d, device=tokens.device)
            pe[:, 0::2] = torch.sin(pos * freq)
            pe[:, 1::2] = torch.cos(pos * freq)
            x = x + pe
        return self.drop(x)

    def encode(self, src):
        mask = src.eq(0)[:, None, None, :]
        x = self.embed(src, self.src)
        for layer in self.encoder:
            x = layer(x, mask)
        return self.enc_norm(x), mask

    def decode(self, tgt, state):
        memory, sm = state
        t = tgt.size(1)
        tm = (
            torch.triu(torch.ones(t, t, device=tgt.device, dtype=torch.bool), 1)[
                None, None
            ]
            | tgt.eq(0)[:, None, None, :]
        )
        x = self.embed(tgt, self.tgt)
        for layer in self.decoder:
            x = layer(x, memory, tm, sm)
        return self.out(self.dec_norm(x))

    def forward(self, src, tgt):
        return self.decode(tgt, self.encode(src))


class AttentiveGRU(nn.Module):
    def __init__(self, sv, tv, d=128, layers=2, dropout=0.15, **unused):
        super().__init__()
        self.src = nn.Embedding(sv, d, padding_idx=0)
        self.tgt = nn.Embedding(tv, d, padding_idx=0)
        self.encoder = nn.GRU(
            d, d, layers, batch_first=True, dropout=dropout if layers > 1 else 0
        )
        self.cell = nn.GRUCell(2 * d, d)
        self.key = nn.Linear(d, d, bias=False)
        self.query = nn.Linear(d, d, bias=False)
        self.energy = nn.Linear(d, 1, bias=False)
        self.out = nn.Linear(2 * d, tv)
        self.drop = nn.Dropout(dropout)

    def encode(self, src):
        lengths = src.ne(0).sum(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            self.drop(self.src(src)), lengths, batch_first=True, enforce_sorted=False
        )
        memory, h = self.encoder(packed)
        memory, _ = nn.utils.rnn.pad_packed_sequence(
            memory, batch_first=True, total_length=src.size(1)
        )
        return memory, h[-1], src.eq(0), self.key(memory)

    def step(self, token, state):
        memory, h, mask, keys = state
        scores = (
            self.energy(torch.tanh(keys + self.query(h)[:, None]))
            .squeeze(-1)
            .masked_fill(mask, float("-inf"))
        )
        context = (scores.softmax(-1)[:, :, None] * memory).sum(1)
        h = self.cell(torch.cat([self.drop(self.tgt(token)), context], -1), h)
        logits = self.out(self.drop(torch.cat([h, context], -1)))
        return logits, (memory, h, mask, keys)

    def forward(self, src, tgt):
        state = self.encode(src)
        out = []
        for token in tgt.unbind(1):
            logits, state = self.step(token, state)
            out.append(logits)
        return torch.stack(out, 1)


def build(config, sv, tv):
    config = dict(config)
    name = config.pop("architecture")
    if name not in ["transformer", "gru"]:
        raise ValueError(name)
    return (Transformer if name == "transformer" else AttentiveGRU)(sv, tv, **config)


@torch.no_grad()
def generate(model, src, max_len=72):
    model.eval()
    state = model.encode(src)
    ys = torch.full((len(src), 1), 2, dtype=torch.long, device=src.device)
    done = torch.zeros(len(src), dtype=torch.bool, device=src.device)
    for _ in range(max_len):
        if isinstance(model, AttentiveGRU):
            logits, state = model.step(ys[:, -1], state)
        else:
            logits = model.decode(ys, state)[:, -1]
        logits = logits.clone()
        logits[:, [0, 2]] = float("-inf")
        token = logits.argmax(-1)
        token[done] = 3
        ys = torch.cat([ys, token[:, None]], 1)
        done |= token.eq(3)
        if done.all():
            break
    return ys[:, 1:]
