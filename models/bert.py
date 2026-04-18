import torch
import torch.nn as nn

from models.transformer_blocks import EncoderLayer, PositionalEncoding


class BertModel(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, num_layers, d_ff, dropout, seq_len):
        super().__init__()

        self.word_embedding = nn.Embedding(vocab_size, d_model)
        self.segment_embedding = nn.Embedding(2, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len=512)
        # self.pos_encoding = PositionalEncoding(d_model, seq_len)

        self.layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids, segment_ids, padding_mask=None):
        word_embeds = self.word_embedding(input_ids)
        seg_embeds = self.segment_embedding(segment_ids)

        x = word_embeds + seg_embeds
        x = self.pos_encoding(x)
        x = self.dropout(x)

        for layer in self.layers:
            x = layer(x, padding_mask)

        return x