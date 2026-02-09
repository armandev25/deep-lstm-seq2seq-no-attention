import torch
import torch.nn as nn


class Decoder(nn.Module):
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
        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def forward(self, input, hidden, cell):
        """
        input: (batch_size)
        hidden, cell: (num_layers, batch_size, hidden_dim)
        """

        # Add time dimension
        input = input.unsqueeze(0)

        embedded = self.embedding(input)
        output, (hidden, cell) = self.lstm(embedded, (hidden, cell))

        prediction = self.fc_out(output.squeeze(0))

        return prediction, hidden, cell
