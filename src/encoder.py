import torch
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(
        self,
        vocab_size,
        emb_dim=512,
        hidden_dim=512,
        num_layers=5,
        dropout=0.3,
    ):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.lstm = nn.LSTM(
            emb_dim,
            hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )

    def forward(self, src):
        """
        src: (seq_len, batch_size)
        """
        embedded = self.embedding(src)
        outputs, (hidden, cell) = self.lstm(embedded)

        # We return only the final hidden & cell states
        return hidden, cell
