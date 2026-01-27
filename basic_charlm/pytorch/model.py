import torch
import torch.nn as nn

class CharTransformerLM(nn.Module):
    def __init__(self, vocab_size=256, d_model=256, n_heads=8, ffn_dim=512, max_seq=64):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ffn_dim,
            activation='relu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        emb = self.embed(x)
        out = self.transformer(emb)
        logits = self.lm_head(out)
        return logits
