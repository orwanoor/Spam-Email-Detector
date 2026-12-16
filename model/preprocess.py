import re
import string
from collections import Counter
import torch

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
MAX_LEN = 100


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(f"[{re.escape(string.digits)}]", " ", text)
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    return clean_text(text).split()


def build_vocab(texts: list[str], min_freq: int = 2, max_size: int = 5000) -> dict[str, int]:
    counter = Counter()
    for t in texts:
        counter.update(tokenize(t))

    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    most_common = [
        word for word, freq in counter.most_common()
        if freq >= min_freq and word not in vocab
    ][: max_size - len(vocab)]

    for idx, word in enumerate(most_common, start=len(vocab)):
        vocab[word] = idx

    return vocab


def encode_text(text: str, vocab: dict[str, int], max_len: int = MAX_LEN) -> list[int]:
    unk_idx = vocab.get(UNK_TOKEN, 1)
    pad_idx = vocab.get(PAD_TOKEN, 0)
    ids = [vocab.get(tok, unk_idx) for tok in tokenize(text)][:max_len]
    if len(ids) < max_len:
        ids.extend([pad_idx] * (max_len - len(ids)))
    return ids


def texts_to_tensor(texts: list[str], vocab: dict[str, int], max_len: int = MAX_LEN) -> torch.Tensor:
    return torch.tensor([encode_text(t, vocab, max_len) for t in texts], dtype=torch.long)