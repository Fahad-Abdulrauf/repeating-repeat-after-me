"""Character data and the tokenizer used by the synthetic experiments."""

import random
import string

import numpy as np
import torch


class CharacterTokenizer:
    """Map lowercase letters and four task symbols to integer IDs."""

    def __init__(self, vocab_size):
        letters = string.ascii_lowercase[:vocab_size]
        self.to_token = {char: i for i, char in enumerate(letters)}
        self.to_token.update({"$": vocab_size, "|": vocab_size + 1,
                              ".": vocab_size + 2, "*": vocab_size + 3})
        self.to_char = {i: char for char, i in self.to_token.items()}
        self.bos_token_id = self.to_token["$"]
        self.eos_token_id = self.to_token["."]

    def __call__(self, text):
        return torch.tensor([self.to_token[c] for c in text], dtype=torch.long)

    def decode(self, tokens):
        return "".join(self.to_char[int(token)] for token in tokens.detach().cpu())

    def __len__(self):
        return len(self.to_token)


def random_string(length, vocab_size):
    alphabet = string.ascii_lowercase[:vocab_size]
    return "".join(np.random.choice(list(alphabet), size=length))


def sample_copy(length, vocab_size=26, answer_length=0):
    """Make one serialized copy example: ``$source|answer.``."""
    source = random_string(length, vocab_size)
    answer = source[:answer_length] if answer_length > 0 else source
    return f"${source}|{answer}."


def all_ngrams(source, n_gram, answer_length=0):
    """Return candidate keys that leave room for the requested answer."""
    if answer_length > 0:
        limit = len(source) - n_gram - answer_length - 1
    else:
        limit = len(source) - n_gram - 1
    candidates = [source[i:i + n_gram] for i in range(max(0, limit))]
    return candidates


def sample_source_with_unique_key(length, n_gram, vocab_size=26, answer_length=0):
    for _ in range(10):
        source = random_string(length, vocab_size)
        keys = all_ngrams(source, n_gram, answer_length)
        if any(keys.count(key) == 1 for key in keys):
            return source, keys
    raise ValueError(f"No unique {n_gram}-gram found in a length-{length} string")


def make_tokenizer(vocab_size=26):
    tokenizer = CharacterTokenizer(vocab_size)
    return tokenizer, tokenizer.to_token, tokenizer.to_char
