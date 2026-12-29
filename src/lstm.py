import copy
import logging
from collections import Counter

import numpy as np
import torch
from omegaconf import OmegaConf
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch import nn

log = logging.getLogger(__name__)
PAD, UNK = 0, 1


def build_vocab(texts, size):
    counts = Counter(token for text in texts for token in text.split())
    ranked = sorted(counts, key=lambda token: (-counts[token], token))[: size - 2]
    return {token: index for index, token in enumerate(ranked, start=2)}


def encode(texts, vocab, max_len):
    return [
        torch.tensor([vocab.get(t, UNK) for t in text.split()[:max_len]] or [UNK])
        for text in texts
    ]


class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, n_classes, cfg):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, cfg["embedding_dim"], padding_idx=PAD)
        # Keras default; N(0, 1) learns much slower here
        nn.init.uniform_(self.embedding.weight, -0.05, 0.05)
        with torch.no_grad():
            self.embedding.weight[PAD].zero_()
        self.spatial_dropout = nn.Dropout1d(cfg["dropout"])
        self.lstm = nn.LSTM(
            cfg["embedding_dim"], cfg["hidden_dim"], batch_first=True, bidirectional=True
        )
        self.head = nn.Sequential(
            nn.Dropout(cfg["dropout"]),
            nn.Linear(2 * cfg["hidden_dim"], 64),
            nn.ReLU(),
            nn.Dropout(cfg["dropout"]),
            nn.Linear(64, n_classes),
        )

    def forward(self, tokens, lengths):
        embedded = self.embedding(tokens)
        embedded = self.spatial_dropout(embedded.transpose(1, 2)).transpose(1, 2)
        states, _ = self.lstm(embedded)  # packed sequences are much slower on CPU
        mask = (torch.arange(states.size(1))[None, :] >= lengths[:, None]).unsqueeze(-1)
        return self.head(states.masked_fill(mask, float("-inf")).amax(dim=1))


def collate(sequences):
    lengths = torch.tensor([len(s) for s in sequences])
    return nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=PAD), lengths


@torch.no_grad()
def predict_proba(model, sequences, batch):
    model.eval()
    logits = [model(*collate(sequences[i : i + batch])) for i in range(0, len(sequences), batch)]
    return torch.cat([torch.softmax(x, dim=1) for x in logits]).numpy()


def fit_predict(cfg, train, test, output):
    seed, cfg = cfg.seed, OmegaConf.to_container(cfg.model)
    torch.manual_seed(seed)
    torch.set_num_threads(cfg["num_threads"])
    torch.use_deterministic_algorithms(True)

    texts, labels = train["text"].tolist(), train["label"].tolist()
    classes = sorted(set(labels))
    targets = torch.tensor([classes.index(label) for label in labels])
    fit_idx, val_idx = train_test_split(
        np.arange(len(labels)), test_size=cfg["val_size"], random_state=seed, stratify=labels
    )
    vocab = build_vocab([texts[i] for i in fit_idx], cfg["vocab_size"])
    sequences = encode(texts, vocab, cfg["max_len"])
    val_sequences = [sequences[i] for i in val_idx]

    model = LSTMClassifier(len(vocab) + 2, len(classes), cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    loss_function = nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)

    best_f1, best_state, waited, history = -1.0, None, 0, []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        order, total = rng.permutation(fit_idx), 0.0
        for start in range(0, len(order), cfg["batch_size"]):
            index = order[start : start + cfg["batch_size"]]
            optimizer.zero_grad()
            loss = loss_function(model(*collate([sequences[i] for i in index])), targets[index])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimizer.step()
            total += loss.item() * len(index)
        predicted = predict_proba(model, val_sequences, cfg["batch_size"]).argmax(axis=1)
        val_f1 = float(f1_score(targets[val_idx].numpy(), predicted, average="macro"))
        history.append({"train_loss": total / len(order), "val_f1_macro": val_f1})
        log.info("epoch %d  loss %.4f  val_f1 %.4f", epoch, total / len(order), val_f1)
        if val_f1 > best_f1:
            best_f1, best_state, waited = val_f1, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited >= cfg["patience"]:
                break

    model.load_state_dict(best_state)
    torch.save(
        {"state_dict": model.state_dict(), "vocab": vocab, "classes": classes, "config": cfg},
        output / "model.pt",
    )
    test_sequences = encode(test["text"], vocab, cfg["max_len"])
    return classes, predict_proba(model, test_sequences, cfg["batch_size"]), best_f1, history
