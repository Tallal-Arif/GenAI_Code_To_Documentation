#!/usr/bin/env python3
"""
Unified pipeline: BPE -> Word2Vec -> LSTM

Steps:
- Load CSV python_functions_and_documentation_dataset.csv
- Train simple BPE on code, doc, or combined text; save tokenizers
- Encode corpus with BPE
- Train Word2Vec on BPE-tokenized sentences; save vectors and diagnostics
- Train single-direction LSTM language model on docstrings (tokenized via BPE or whitespace)

Outputs:
- bpe_code_model.pkl, bpe_doc_model.pkl, bpe_combined_model.pkl (if chosen)
- word2vec/ artifacts
- lstm/ artifacts (metrics, plots, checkpoint)
"""

import os
import sys
import json
import math
import time
import random
import argparse
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

from sklearn.model_selection import train_test_split

# Optional deps
try:
    from gensim.models import Word2Vec
    GENSIM_AVAILABLE = True
except Exception:
    GENSIM_AVAILABLE = False

try:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    NLTK_AVAILABLE = True
except Exception:
    NLTK_AVAILABLE = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Minimal BPE (byte-pair encoding)
# -----------------------------
class SimpleBPE:
    def _init_(self, vocab_size: int = 5000, min_frequency: int = 2):
        self.vocab_size = vocab_size
        self.min_frequency = min_frequency
        self.merges: List[Tuple[str, str]] = []
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}

    def _get_stats(self, corpus: List[List[str]]) -> Dict[Tuple[str, str], int]:
        stats: Dict[Tuple[str, str], int] = {}
        for word in corpus:
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                stats[pair] = stats.get(pair, 0) + 1
        return stats

    def _merge_corpus(self, corpus: List[List[str]], pair: Tuple[str, str]) -> List[List[str]]:
        a, b = pair
        merged = []
        target = a + b
        for word in corpus:
            i = 0
            new_word: List[str] = []
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    new_word.append(target)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            merged.append(new_word)
        return merged

    def fit(self, texts: List[str]):
        # Build initial corpus as character-level with end-of-word marker
        corpus: List[List[str]] = []
        for t in texts:
            for token in t.split():
                if not token:
                    continue
                corpus.append(list(token) + ["</w>"])

        # Frequency filter on initial symbols
        # We won't drop rare chars to keep coverage; merges depend on pair stats.

        vocab_size_target = max(self.vocab_size, 100)
        while True:
            stats = self._get_stats(corpus)
            # remove pairs below min_frequency
            stats = {k: v for k, v in stats.items() if v >= self.min_frequency}
            if not stats:
                break
            best = max(stats, key=stats.get)
            corpus = self._merge_corpus(corpus, best)
            self.merges.append(best)
            # Stop when approximate vocab size reached
            # Vocab is set of all symbols currently present
            symbols = set(s for word in corpus for s in word)
            if len(symbols) >= vocab_size_target:
                break

        # Build vocabulary mapping
        symbols = sorted(set(s for word in corpus for s in word))
        self.token_to_id = {s: i for i, s in enumerate(symbols)}
        self.id_to_token = {i: s for s, i in self.token_to_id.items()}

    def encode_word(self, token: str) -> List[str]:
        # Greedy application of learned merges
        if not token:
            return []
        symbols = list(token) + ["</w>"]
        for a, b in self.merges:
            i = 0
            new_symbols: List[str] = []
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                    new_symbols.append(a + b)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols
        return symbols

    def encode(self, text: str) -> List[str]:
        pieces: List[str] = []
        for tok in text.split():
            pieces.extend(self.encode_word(tok))
        return pieces

    def save(self, path: str):
        import pickle
        with open(path, "wb") as f:
            pickle.dump({
                "vocab_size": self.vocab_size,
                "min_frequency": self.min_frequency,
                "merges": self.merges,
                "token_to_id": self.token_to_id,
            }, f)

    @staticmethod
    def load(path: str) -> "SimpleBPE":
        import pickle
        with open(path, "rb") as f:
            data = pickle.load(f)
        obj = SimpleBPE(vocab_size=data.get("vocab_size", 5000), min_frequency=data.get("min_frequency", 2))
        obj.merges = data.get("merges", [])
        obj.token_to_id = data.get("token_to_id", {})
        obj.id_to_token = {i: s for s, i in obj.token_to_id.items()}
        return obj

# -----------------------------
# Word2Vec utilities
# -----------------------------
def train_word2vec(tokenized_sentences: List[List[str]], out_dir: str, vector_size: int = 128, window: int = 5,
                   min_count: int = 2, workers: int = 4, epochs: int = 10) -> Optional[dict]:
    os.makedirs(out_dir, exist_ok=True)
    if not GENSIM_AVAILABLE:
        print("gensim not available; skipping Word2Vec training")
        return None
    model = Word2Vec(sentences=tokenized_sentences, vector_size=vector_size, window=window,
                     min_count=min_count, workers=workers, sg=1, epochs=epochs)
    model.save(os.path.join(out_dir, "w2v.model"))
    model.wv.save_word2vec_format(os.path.join(out_dir, "vectors.txt"))
    info = {
        "vector_size": vector_size,
        "vocab_size": len(model.wv),
        "window": window,
        "epochs": epochs,
    }
    with open(os.path.join(out_dir, "model_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    return info

# -----------------------------
# Dataset and tokenizer wrapper for LSTM
# -----------------------------
class BPETokenizerWrapper:
    def _init_(self, bpe: SimpleBPE):
        self.bpe = bpe
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"
        self.special_tokens = [self.pad_token, self.unk_token, self.bos_token, self.eos_token]
        # Build combined vocab: special tokens + BPE symbols
        self.token_to_id: Dict[str, int] = {t: i for i, t in enumerate(self.special_tokens)}
        offset = len(self.token_to_id)
        for s in sorted(self.bpe.token_to_id.keys()):
            if s not in self.token_to_id:
                self.token_to_id[s] = offset
                offset += 1
        self.id_to_token: Dict[int, str] = {i: t for t, i in self.token_to_id.items()}

    def encode(self, text: str) -> List[int]:
        pieces = [self.bos_token] + self.bpe.encode(text) + [self.eos_token]
        return [self.token_to_id.get(p, self.token_to_id[self.unk_token]) for p in pieces]

    def decode(self, ids: List[int]) -> str:
        toks = [self.id_to_token.get(i, self.unk_token) for i in ids]
        toks = [t for t in toks if t not in {self.bos_token, self.eos_token, self.pad_token}]
        return " ".join(toks)

class LMDocDataset(Dataset):
    def _init_(self, texts: List[str], tokenizer, max_length: int = 256):
        self.examples: List[torch.Tensor] = []
        for t in texts:
            ids = tokenizer.encode(t)
            if len(ids) > max_length:
                ids = ids[:max_length]
                # ensure ends with EOS if truncated
                eos_id = tokenizer.token_to_id[tokenizer.eos_token]
                if ids[-1] != eos_id:
                    ids[-1] = eos_id
            self.examples.append(torch.tensor(ids, dtype=torch.long))
        self.pad_id = tokenizer.token_to_id[tokenizer.pad_token]

    def _len_(self):
        return len(self.examples)

    def _getitem_(self, idx):
        return self.examples[idx]

def collate_batch(batch: List[torch.Tensor], pad_id: int):
    lengths = [len(x) for x in batch]
    batch_padded = pad_sequence(batch, batch_first=True, padding_value=pad_id)
    inputs = batch_padded[:, :-1]
    targets = batch_padded[:, 1:]
    return inputs, targets, torch.tensor([l - 1 for l in lengths], dtype=torch.long)

# -----------------------------
# Single-direction LSTM LM
# -----------------------------
class LSTMLanguageModel(nn.Module):
    def _init_(self, vocab_size: int, embed_dim: int = 256, hidden_dim: int = 512, num_layers: int = 2,
                 dropout: float = 0.3, tie_weights: bool = False):
        super()._init_()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers, dropout=dropout,
                            bidirectional=False, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden_dim, vocab_size)
        if tie_weights and embed_dim == hidden_dim:
            self.proj.weight = self.embedding.weight

    def forward(self, x, lengths):
        emb = self.embedding(x)
        packed = torch.nn.utils.rnn.pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out_packed, _ = self.lstm(packed)
        out, _ = torch.nn.utils.rnn.pad_packed_sequence(out_packed, batch_first=True)
        out = self.dropout(out)
        logits = self.proj(out)
        return logits

@torch.no_grad()
def evaluate(model, data_loader, pad_id: int):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    total_correct = 0
    loss_fn = nn.CrossEntropyLoss(ignore_index=pad_id)
    for inputs, targets, lengths in data_loader:
        inputs = inputs.to(DEVICE)
        targets = targets.to(DEVICE)
        lengths = lengths.to(DEVICE)
        logits = model(inputs, lengths)
        vocab_size = logits.size(-1)
        loss = loss_fn(logits.reshape(-1, vocab_size), targets.reshape(-1))
        pred = torch.argmax(logits, dim=-1)
        mask = (targets != pad_id)
        correct = (pred == targets) & mask
        total_correct += correct.sum().item()
        num_tokens = mask.sum().item()
        total_loss += loss.item() * num_tokens
        total_tokens += num_tokens
    avg_loss = total_loss / max(1, total_tokens)
    ppl = math.exp(avg_loss) if avg_loss < 20 else float('inf')
    acc = total_correct / max(1, total_tokens)
    return avg_loss, ppl, acc

@torch.no_grad()
def compute_bleu(model, data_loader, tokenizer: BPETokenizerWrapper, pad_id: int, num_batches: int = 10):
    if not NLTK_AVAILABLE:
        return 0.0
    model.eval()
    smoothie = SmoothingFunction().method4
    scores: List[float] = []
    for b_idx, (inputs, targets, lengths) in enumerate(data_loader):
        if b_idx >= num_batches:
            break
        inputs = inputs.to(DEVICE)
        lengths = lengths.to(DEVICE)
        logits = model(inputs, lengths)
        pred_ids = torch.argmax(logits, dim=-1).cpu().tolist()
        tgt_ids = targets[:, :logits.size(1)].cpu().tolist()
        for pred, tgt in zip(pred_ids, tgt_ids):
            pred_text = tokenizer.decode(pred)
            tgt_text = tokenizer.decode(tgt)
            ref = [tgt_text.split()]
            hyp = pred_text.split()
            if len(hyp) == 0 or len(ref[0]) == 0:
                scores.append(0.0)
                continue
            scores.append(sentence_bleu(ref, hyp, smoothing_function=smoothie))
    return float(np.mean(scores)) if scores else 0.0

# -----------------------------
# Main pipeline
# -----------------------------
def main():
    parser = argparse.ArgumentParser(description="Run BPE -> Word2Vec -> LSTM pipeline")
    parser.add_argument("--csv", type=str, default="python_functions_and_documentation_dataset.csv")
    parser.add_argument("--samples", type=int, default=5000, help="0 for full dataset")
    parser.add_argument("--bpe_vocab", type=int, default=5000)
    parser.add_argument("--bpe_min_freq", type=int, default=2)
    parser.add_argument("--bpe_on", type=str, choices=["code", "doc", "combined"], default="doc")
    parser.add_argument("--word2vec", action="store_true", help="Train Word2Vec on BPE tokens")
    parser.add_argument("--w2v_dim", type=int, default=128)
    parser.add_argument("--w2v_window", type=int, default=5)
    parser.add_argument("--w2v_min_count", type=int, default=2)
    parser.add_argument("--w2v_epochs", type=int, default=10)
    parser.add_argument("--lstm", action="store_true", help="Train LSTM language model")
    parser.add_argument("--output_bpe_dir", type=str, default=".")
    parser.add_argument("--word2vec_dir", type=str, default="word2vec")
    parser.add_argument("--lstm_dir", type=str, default="lstm")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--embed_dim", type=int, default=256)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--max_len", type=int, default=256)
    parser.add_argument("--bleu_batches", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Load dataset
    if not os.path.exists(args.csv):
        print(f"CSV not found: {args.csv}")
        sys.exit(1)
    df = pd.read_csv(args.csv)
    if args.samples and args.samples > 0 and len(df) > args.samples:
        df = df.head(args.samples)

    for col in ["code", "docstring"]:
        if col not in df.columns:
            # proceed with available text; require docstring for LSTM
            pass

    code_texts = df["code"].fillna("").astype(str).tolist() if "code" in df.columns else []
    doc_texts = df["docstring"].fillna("").astype(str).tolist() if "docstring" in df.columns else []

    # Choose corpus for BPE
    if args.bpe_on == "code":
        bpe_corpus_texts = code_texts
        bpe_model_path = os.path.join(args.output_bpe_dir, "bpe_code_model.pkl")
    elif args.bpe_on == "combined":
        bpe_corpus_texts = (code_texts + doc_texts) if code_texts else doc_texts
        bpe_model_path = os.path.join(args.output_bpe_dir, "bpe_combined_model.pkl")
    else:
        bpe_corpus_texts = doc_texts
        bpe_model_path = os.path.join(args.output_bpe_dir, "bpe_doc_model.pkl")

    # Train BPE
    print("Training SimpleBPE ...")
    bpe = SimpleBPE(vocab_size=args.bpe_vocab, min_frequency=args.bpe_min_freq)
    bpe.fit(bpe_corpus_texts)
    bpe.save(bpe_model_path)
    print(f"Saved BPE model to {bpe_model_path}")

    # Prepare tokenized sentences for Word2Vec
    tokenized_sentences: List[List[str]] = []
    for t in bpe_corpus_texts:
        tokenized_sentences.append(bpe.encode(t))

    # Train Word2Vec if requested
    if args.word2vec:
        info = train_word2vec(tokenized_sentences, args.word2vec_dir, vector_size=args.w2v_dim,
                              window=args.w2v_window, min_count=args.w2v_min_count, epochs=args.w2v_epochs)
        if info:
            print(f"Word2Vec trained: {info['vocab_size']} vocab, {info['vector_size']}D")

    # LSTM LM on docstrings (requires docstrings)
    if args.lstm:
        if not doc_texts:
            raise ValueError("No 'docstring' column found for LSTM training")

        # Train/val/test split
        train_texts, tmp_texts = train_test_split(doc_texts, test_size=0.2, random_state=args.seed)
        val_texts, test_texts = train_test_split(tmp_texts, test_size=0.5, random_state=args.seed)

        tokenizer = BPETokenizerWrapper(bpe)
        train_ds = LMDocDataset(train_texts, tokenizer, max_length=args.max_len)
        val_ds = LMDocDataset(val_texts, tokenizer, max_length=args.max_len)
        test_ds = LMDocDataset(test_texts, tokenizer, max_length=args.max_len)

        pad_id = tokenizer.token_to_id[tokenizer.pad_token]
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                  collate_fn=lambda b: collate_batch(b, pad_id))
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                                collate_fn=lambda b: collate_batch(b, pad_id))
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                                 collate_fn=lambda b: collate_batch(b, pad_id))

        model = LSTMLanguageModel(
            vocab_size=len(tokenizer.token_to_id),
            embed_dim=args.embed_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            dropout=args.dropout,
            tie_weights=False,
        ).to(DEVICE)

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
        loss_fn = nn.CrossEntropyLoss(ignore_index=pad_id)
        grad_clip = 1.0

        os.makedirs(args.lstm_dir, exist_ok=True)
        best_val = float('inf')
        patience = 4
        wait = 0
        train_losses: List[float] = []
        val_losses: List[float] = []
        train_accs: List[float] = []
        val_accs: List[float] = []

        for epoch in range(1, args.epochs + 1):
            model.train()
            epoch_loss = 0.0
            epoch_tokens = 0
            train_correct = 0
            train_tokens = 0
            for inputs, targets, lengths in train_loader:
                inputs = inputs.to(DEVICE)
                targets = targets.to(DEVICE)
                lengths = lengths.to(DEVICE)
                optimizer.zero_grad(set_to_none=True)
                logits = model(inputs, lengths)
                vocab_size = logits.size(-1)
                loss = loss_fn(logits.reshape(-1, vocab_size), targets.reshape(-1))
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

                with torch.no_grad():
                    pred = torch.argmax(logits, dim=-1)
                    mask = (targets != pad_id)
                    correct = (pred == targets) & mask
                    train_correct += correct.sum().item()
                    num_tokens = mask.sum().item()
                    train_tokens += num_tokens
                epoch_loss += loss.item() * num_tokens
                epoch_tokens += num_tokens

            train_avg = epoch_loss / max(1, epoch_tokens)
            train_acc = train_correct / max(1, train_tokens)
            train_losses.append(train_avg)
            train_accs.append(train_acc)

            val_loss, val_ppl, val_acc = evaluate(model, val_loader, pad_id)
            val_losses.append(val_loss)
            val_accs.append(val_acc)
            scheduler.step(val_loss)

            print(f"Epoch {epoch}/{args.epochs} - train_loss {train_avg:.4f} train_acc {train_acc:.4f} val_loss {val_loss:.4f} val_acc {val_acc:.4f} val_ppl {val_ppl:.2f}")

            if val_loss < best_val - 1e-4:
                best_val = val_loss
                wait = 0
                torch.save({
                    "model_state": model.state_dict(),
                    "config": vars(args),
                    "vocab": tokenizer.token_to_id,
                }, os.path.join(args.lstm_dir, "lstm_best.pt"))
            else:
                wait += 1
                if wait >= patience:
                    print("Early stopping triggered")
                    break

        # Load best and evaluate
        ckpt_path = os.path.join(args.lstm_dir, "lstm_best.pt")
        if os.path.exists(ckpt_path):
            state = torch.load(ckpt_path, map_location=DEVICE)
            model.load_state_dict(state["model_state"]) 

        test_loss, test_ppl, test_acc = evaluate(model, test_loader, pad_id)
        bleu = compute_bleu(model, test_loader, tokenizer, pad_id, num_batches=args.bleu_batches)

        metrics = {
            "val_loss": val_losses[-1] if val_losses else None,
            "val_perplexity": math.exp(val_losses[-1]) if val_losses else None,
            "val_accuracy": val_accs[-1] if val_accs else None,
            "train_loss_last": train_losses[-1] if train_losses else None,
            "train_accuracy_last": train_accs[-1] if train_accs else None,
            "test_loss": test_loss,
            "test_perplexity": test_ppl,
            "test_accuracy": test_acc,
            "bleu": bleu,
            "device": str(DEVICE),
        }
        with open(os.path.join(args.lstm_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
        print("LSTM metrics saved to", os.path.join(args.lstm_dir, "metrics.json"))

    print("\nPipeline completed.")

if _name_ == "_main_":
    main()