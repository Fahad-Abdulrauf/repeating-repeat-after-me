"""Character LSTM used in the synthetic experiments."""

import math

import torch
from torch import nn


class LSTM(nn.Module):
    def __init__(self, embedding_dim, vocab_size, num_layers, dropout_rate=0.65):
        super().__init__()
        self.num_layers = num_layers
        self.n_embd = embedding_dim
        self.word_embeddings = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=embedding_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout_rate,
        )
        self.head = nn.Linear(embedding_dim, vocab_size)
        self.init_weights()

    def init_weights(self):
        embedding_range = 0.1
        weight_range = 1 / math.sqrt(self.n_embd)
        self.word_embeddings.weight.data.uniform_(-embedding_range, embedding_range)
        self.head.weight.data.uniform_(-weight_range, weight_range)
        self.head.bias.data.zero_()

        # Preserve the initialization routine used in the project runs.
        for i in range(self.num_layers):
            self.lstm.all_weights[i][0] = torch.FloatTensor(
                self.n_embd, self.n_embd
            ).uniform_(-weight_range, weight_range)
            self.lstm.all_weights[i][1] = torch.FloatTensor(
                self.n_embd, self.n_embd
            ).uniform_(-weight_range, weight_range)

    def init_hidden(self, batch_size, device):
        shape = (self.num_layers, batch_size, self.n_embd)
        hidden = torch.zeros(shape, device=device)
        cell = torch.zeros(shape, device=device)
        return hidden, cell

    def forward(self, tokens, state):
        embedded = self.word_embeddings(tokens)
        output, state = self.lstm(embedded, state)
        return self.head(output), state
