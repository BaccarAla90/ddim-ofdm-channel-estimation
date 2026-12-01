import torch
import math
from torch import nn
import copy
import torch.nn.functional as F

'''Positional Encoding'''
class PositionalEncoding(nn.Module):
    def __init__(self, d_model=128, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return x

'''Time encoding'''
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, d_model=128):
        super().__init__()
        half = d_model // 2
        div_term = torch.exp(
            torch.arange(half, dtype=torch.float) * (-math.log(10000.0) / half)
        )
        self.register_buffer("div_term", div_term)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
    def forward(self, t):
        # t: (B,) -> (B, 1), multiplied by (1, d_model // 2) -> (B, d_model // 2)
        angles = t.float().unsqueeze(1) * self.div_term.unsqueeze(0)
        # Concatenate sin and cos -> (B, d_model)
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        # Learned projection -> (B, d_model)
        return self.mlp(emb)


'''Attention Mechanism'''

def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.size(-1)
    scores = (Q @ K.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    attention_weights = F.softmax(scores, dim=-1)
    output = attention_weights @ V
    return output, attention_weights

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=512, num_heads=8):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0)
        Q = self.W_q(q)
        K = self.W_k(k)
        V = self.W_v(v)
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        attn_output, attn_weights = scaled_dot_product_attention(Q, K, V, mask=mask)
        concat_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        final_output = self.W_o(concat_output)
        return final_output, attn_weights

class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model=512, d_ff=512, dropout=0.0):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = self.linear1(x)
        out = F.relu(out)
        out = self.dropout(out)
        out = self.linear2(out)
        return out
'''1-encoder layer'''

class EncoderLayer(nn.Module):
    def __init__(self, d_model=512, num_heads=8, d_ff=512, dropout=0.0):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        attn_output, _ = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        return x

'''Full Transformer Encoder'''
class Encoder(nn.Module):
    def __init__(self, d_model=512, num_heads=8, d_ff=512, num_layers=4, dropout=0.0):
        super().__init__()
        self.project=nn.Linear(2, d_model)
        self.pos_encoding = PositionalEncoding(d_model)
        self.time_enc=SinusoidalTimeEmbedding(d_model)
        layer = EncoderLayer(d_model, num_heads, d_ff, dropout)
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x,t, mask=None):
        x = self.project(x)
        x = self.pos_encoding(x)
        x = x + self.time_enc(t).unsqueeze(1)  # <-- 3. (B, 64, d_model) + (B, 1, d_model)
        x = self.dropout(x)
        for layer in self.layers:
            x = layer(x, mask)
        x = self.norm(x)
        return x

'''Transformer Class'''
class Transformer(nn.Module):
    def __init__(self, d_model=512, num_heads=8, d_ff=2048, num_layers=2):
        super().__init__()
        self.encoder = Encoder(d_model, num_heads, d_ff, num_layers)
        # Squishes the 512 dimensions down into 2 categories (Positive or Negative)
        self.output_proj = nn.Linear(d_model, 2)

    def forward(self, x,t, mask=None):
        x = self.encoder(x,t, mask)
        noise = self.output_proj(x)
        return noise


