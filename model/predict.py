import os
import torch
from .dl_model import SpamLSTMClassifier
from .preprocess import MAX_LEN, texts_to_tensor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VOCAB_PATH = os.path.join(BASE_DIR, "vocab.pt")
MODEL_PATH = os.path.join(BASE_DIR, "spam_lstm.pt")

_device = torch.device("cpu")
_bundle = torch.load(VOCAB_PATH, map_location=_device)
_vocab = _bundle["vocab"]
_max_len = _bundle.get("max_len", MAX_LEN)

_model = SpamLSTMClassifier(
    vocab_size=len(_vocab),
    embed_dim=64,
    hidden_dim=64,
    dropout=0.4,
).to(_device)
_model.load_state_dict(torch.load(MODEL_PATH, map_location=_device))
_model.eval()


def inference(text: str) -> tuple[str, float]:
    tensor_x = texts_to_tensor([text], _vocab, _max_len).to(_device)
    with torch.no_grad():
        prob_spam = float(torch.sigmoid(_model(tensor_x))[0].item())
    if prob_spam >= 0.5:
        return "Spam", prob_spam
    return "Ham", 1.0 - prob_spam


def predict_spam(text: str) -> tuple[str, float]:
    return inference(text)