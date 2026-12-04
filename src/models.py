import torch
import torch.nn as nn


class BiGRUClassifier(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim,
        hidden_dim,
        num_classes,
        num_layers=1,
        dropout=0.3,
        pad_idx=0,
    ):
        super().__init__()

        self.pad_idx = pad_idx

        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=pad_idx
        )

        self.dropout = nn.Dropout(dropout)

        self.gru = nn.GRU(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True
        )

        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, input_ids):
        lengths = (input_ids != self.pad_idx).sum(dim=1)
        lengths = lengths.clamp(min=1).cpu()

        emb = self.dropout(self.embedding(input_ids))

        packed = nn.utils.rnn.pack_padded_sequence(
            emb,
            lengths,
            batch_first=True,
            enforce_sorted=False
        )

        packed_out, _ = self.gru(packed)

        out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=input_ids.size(1)
        )

        mask = (input_ids != self.pad_idx).unsqueeze(-1).float()

        summed = (out * mask).sum(dim=1)

        valid_lengths = mask.sum(dim=1).clamp(min=1.0)

        pooled = summed / valid_lengths

        return self.fc(self.dropout(pooled))
