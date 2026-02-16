from typing import TypedDict
from numpy import dtype
import torch
import torch.nn.functional as F
from torch import Tensor, arange, bfloat16, device
import torch.nn as nn
from torch.amp import custom_fwd
from flash_attn import flash_attn_func


class ModelConfig(TypedDict):
    vocab_size: int
    context_length: int
    rope_frequency: int
    d_model: int
    d_attn: int
    d_ff: int
    num_heads: int
    num_kv_heads: int
    num_trf_blocks: int
    drop_rate: float
    attn_bias: bool
    ff_bias: bool


class RotaryPositionalEmbeddings(nn.Module):
    def __init__(
        self, d_model: int, base_freq: int = 10_000, context_length: int = 1024
    ):
        super().__init__()
        self.d_model = d_model
        self.base_freq = base_freq
        self.context_length = context_length
        self.sin_cache = None
        self.cos_cache = None

    def _precompute_sin_cos(self, device):
        theta_i = 1 / (
            self.base_freq ** (torch.arange(0, self.d_model, 2) / self.d_model)
        )
        m = torch.arange(self.context_length)
        theta_mi = torch.einsum(
            "m,d -> md",
            m,
            theta_i,
        )
        theta_mi = torch.cat((theta_mi, theta_mi), dim=1)

        # TODO: Improve
        self.sin_cache = theta_mi.sin().unsqueeze(dim=0).to(device)
        self.cos_cache = theta_mi.cos().unsqueeze(dim=0).to(device)

    def _neg_half(self, x: Tensor):
        d_half = self.d_model // 2
        return torch.cat((-x[:, :, d_half:], x[:, :, :d_half]), dim=-1)

    def forward(self, x: Tensor):
        if self.sin_cache is None or self.cos_cache is None:
            self._precompute_sin_cos(x.device)
        # NOTE: self.sin_cache and self.cos_cache will always be not None at this point
        # This check is performed to satisfy pyright type checking
        if self.sin_cache is not None and self.cos_cache is not None:
            # print(x.shape)
            # print(self.cos_cache[:, : x.shape[1], :].shape)
            x_neg_half = self._neg_half(x)
            x_with_rope = (
                x * self.cos_cache[:, : x.shape[1], :]
                + x_neg_half * self.sin_cache[:, : x.shape[1], :]
            )
            return x_with_rope


class LayerNorm(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.eps = 1e-5
        self.shift = nn.Parameter(torch.zeros(d_model))
        self.scale = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        return x_norm * self.scale + self.shift


class GPQAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_attn: int,
        num_heads: int,
        num_kv_heads: int,
        context_length: int,
        drop_rate: float,
        attn_bias: bool,
        use_flash_attention=True,
    ):
        super().__init__()
        assert d_model % num_heads == 0
        assert num_heads % num_kv_heads == 0

        self.use_flash_attention = use_flash_attention

        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads

        self.dropout = nn.Dropout(drop_rate)
        self.d_attn = d_attn

        self.head_dim = d_attn // num_heads
        self.queries_per_kv_head = num_heads // num_kv_heads
        self.kv_out_dim = self.head_dim * num_kv_heads
        self.attn_scale = self.head_dim**0.5

        self.k_proj = nn.Linear(d_model, self.kv_out_dim, attn_bias)
        self.v_proj = nn.Linear(d_model, self.kv_out_dim, attn_bias)
        self.q_proj = nn.Linear(d_model, d_attn, attn_bias)
        # TODO: The same RoPE module should be shared by all trf blocks
        self.rope_k = RotaryPositionalEmbeddings(self.kv_out_dim, 512)
        self.rope_q = RotaryPositionalEmbeddings(self.d_attn, 512)

        self.register_buffer(
            "attn_mask",
            torch.triu(torch.ones((context_length, context_length)), diagonal=1),
        )
        self.out_proj = nn.Linear(d_attn, d_model)

        nn.init.kaiming_normal_(self.k_proj.weight)
        nn.init.kaiming_normal_(self.v_proj.weight)
        nn.init.kaiming_normal_(self.q_proj.weight)
        nn.init.kaiming_normal_(self.out_proj.weight)

    def forward(self, x: torch.Tensor):
        batch_size, seq_len, _ = x.shape

        K: Tensor = self.k_proj(x)
        V: Tensor = self.v_proj(x)
        Q: Tensor = self.q_proj(x)

        K = self.rope_k(K)
        Q = self.rope_q(Q)

        # NOTE: Flash attention increases training speed by about 10%
        if self.use_flash_attention:
            # Flast attention requires all tensor to use bfloat16 / float16
            K, V, Q = K.to(torch.bfloat16), V.to(torch.bfloat16), Q.to(torch.bfloat16)

            K = K.view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
            V = V.view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
            Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim)

            if self.training:
                dropout = self.dropout.p
            else:
                dropout = 0.0
            context_vec = flash_attn_func(Q, K, V, dropout, causal=True)

        else:
            # Shape: [batch_size, num_kv_heads, seq_len, head_dim]
            K = K.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(
                1, 2
            )
            V = V.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(
                1, 2
            )
            Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(
                1, 2
            )

            K = K.repeat_interleave(self.queries_per_kv_head, dim=1)
            V = V.repeat_interleave(self.queries_per_kv_head, dim=1)

            attn_scores = Q @ K.transpose(2, 3)

            mask = self.attn_mask.bool()[:seq_len, :seq_len]
            attn_scores.masked_fill_(mask, -torch.inf)

            attn_weights = torch.softmax(attn_scores / self.attn_scale, dim=-1)
            attn_weights = self.dropout(attn_weights)

            context_vec = (attn_weights @ V).transpose(1, 2)

        context_vec = context_vec.contiguous().view(batch_size, seq_len, self.d_attn)
        context_vec = self.out_proj(context_vec)
        return context_vec


class FeedForwardSwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, ff_bias=False):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=ff_bias)
        self.w2 = nn.Linear(d_model, d_ff, bias=ff_bias)
        self.w3 = nn.Linear(d_ff, d_model, bias=ff_bias)

        nn.init.kaiming_normal_(self.w1.weight, nonlinearity="leaky_relu")
        nn.init.kaiming_normal_(self.w2.weight)
        nn.init.kaiming_normal_(self.w3.weight)

    def forward(self, x: Tensor):
        gate = F.silu(self.w1(x))
        data = self.w2(x)
        return self.w3(gate * data)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = LayerNorm(cfg["d_model"])
        self.ff_norm = LayerNorm(cfg["d_model"])
        self.dropout = nn.Dropout(cfg["drop_rate"])

        self.attn = GPQAttention(
            d_model=cfg["d_model"],
            d_attn=cfg["d_attn"],
            num_heads=cfg["num_heads"],
            num_kv_heads=cfg["num_kv_heads"],
            context_length=cfg["context_length"],
            drop_rate=cfg["drop_rate"],
            attn_bias=cfg["attn_bias"],
        )
        self.ff = FeedForwardSwiGLU(
            d_model=cfg["d_model"], d_ff=cfg["d_ff"], ff_bias=cfg["ff_bias"]
        )

    def forward(self, x: Tensor):
        skip_connection = x
        x = self.attn_norm(x)
        x = self.attn(x)
        x = self.dropout(x)
        x = x + skip_connection

        skip_connection = x
        # Cast to float32, as bfloat16 leads to poor convergence
        # with torch.autocast(str(x.device), dtype=torch.float32):
        x = self.ff_norm(x)
        x = self.ff(x)
        x = self.dropout(x)
        x = x + skip_connection
        return x


class TransformerModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.token_embd = nn.Embedding(cfg["vocab_size"], cfg["d_model"])
        self.rope = RotaryPositionalEmbeddings(
            cfg["d_model"], cfg["rope_frequency"], cfg["context_length"]
        )
        # self.pos_embd = nn.Embedding(cfg["context_length"], cfg["d_model"])
        self.embd_drop = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["num_trf_blocks"])]
        )
        self.out_norm = LayerNorm(cfg["d_model"])
        self.out_head = nn.Linear(cfg["d_model"], cfg["vocab_size"], bias=False)
        self.out_head.weight = self.token_embd.weight

    def forward(self, x: Tensor):
        _, seq_len = x.shape
        x = self.token_embd(x)
        # x_token_embd = self.token_embd(x)
        # x_pos_embd = self.pos_embd(torch.arange(seq_len, device=x.device))
        # x = x_token_embd + x_pos_embd

        x = self.embd_drop(x)
        x = self.trf_blocks(x)
        x = self.out_norm(x)
        x = self.out_head(x)

        return x
