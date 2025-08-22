import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadAttention(nn.Module):
    """多头注意力机制"""
    def __init__(self, d_model, n_heads, dropout=0.3):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True  # 启用batch_first
        )
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, query, key, value, mask=None):
        # mask为布尔类型：True表示需要屏蔽（填充位置）
        attn_output, _ = self.attention(query, key, value, key_padding_mask=mask)
        attn_output = self.dropout(attn_output)
        return self.norm(query + attn_output)  # 残差连接 + 层归一化


class PositionWiseFeedForward(nn.Module):
    """位置前馈网络"""
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        residual = x
        x = self.fc1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return self.norm(residual + x)  # 残差连接 + 层归一化


class EncoderBlock(nn.Module):
    """Transformer编码器块"""
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff, dropout)

    def forward(self, x, mask=None):
        x = self.self_attn(x, x, x, mask)  # 传递布尔类型mask
        x = self.feed_forward(x)
        return x


class PositionalEncoding(nn.Module):
    """位置编码"""
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # 位置编码矩阵：(max_len, 1, d_model)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x形状：(batch_size, seq_len, d_model)
        seq_len = x.size(1)
        pe = self.pe[:seq_len].transpose(0, 1)  # 转置为(1, seq_len, d_model)
        x = x + pe  # 叠加位置编码
        return self.dropout(x)


class TransformerClassifier(nn.Module):
    """基于Transformer的序列分类器"""
    def __init__(self, vocab_size, d_model, n_layers, n_heads, d_ff, num_classes, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)
        self.layers = nn.ModuleList([
            EncoderBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.classifier = nn.Linear(d_model, num_classes)
        self.d_model = d_model

    def forward(self, x, mask=None):
        # x形状：(batch_size, seq_len)
        x = self.embedding(x) * math.sqrt(self.d_model)  # 词嵌入 + 缩放
        x = self.pos_encoder(x)  # 叠加位置编码

        for layer in self.layers:
            x = layer(x, mask)  # 传递布尔类型mask

        x = x[:, 0, :]
        logits = self.classifier(x)
        return logits