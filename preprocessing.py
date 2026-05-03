"""
preprocessing.py — Text preprocessing for emotion detection.
Supports TF-IDF vectorization (for MLP/Autoencoder) and
tokenization + padding (for RNN/LSTM/BiLSTM).
"""

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import Counter
import re


class TextPreprocessor:
    """Handles both TF-IDF and sequence-based preprocessing."""

    def __init__(self, max_features_tfidf=5000, max_vocab_seq=10000, max_seq_length=64):
        self.max_features_tfidf = max_features_tfidf
        self.max_vocab_seq = max_vocab_seq
        self.max_seq_length = max_seq_length

        # TF-IDF
        self.tfidf = TfidfVectorizer(
            max_features=max_features_tfidf,
            stop_words="english",
            ngram_range=(1, 2),
        )

        # Vocabulary for sequence models
        self.word2idx = {"<PAD>": 0, "<UNK>": 1}
        self.vocab_size = 2

    @staticmethod
    def clean_text(text):
        """Basic text cleaning."""
        text = text.lower()
        text = re.sub(r"http\S+|www\S+|https\S+", "", text)  # remove URLs
        text = re.sub(r"[^a-zA-Z\s]", "", text)  # keep only letters
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def fit_tfidf(self, texts):
        """Fit TF-IDF on training texts."""
        cleaned = [self.clean_text(t) for t in texts]
        self.tfidf.fit(cleaned)
        return self

    def transform_tfidf(self, texts):
        """Transform texts to TF-IDF vectors."""
        cleaned = [self.clean_text(t) for t in texts]
        return self.tfidf.transform(cleaned).toarray().astype(np.float32)

    def build_vocab(self, texts):
        """Build vocabulary from training texts for sequence models."""
        word_counts = Counter()
        for text in texts:
            tokens = self.clean_text(text).split()
            word_counts.update(tokens)

        # Keep top N words
        most_common = word_counts.most_common(self.max_vocab_seq - 2)
        for word, _ in most_common:
            self.word2idx[word] = len(self.word2idx)

        self.vocab_size = len(self.word2idx)
        print(f"[Preprocessing] Vocabulary size: {self.vocab_size}")
        return self

    def texts_to_sequences(self, texts):
        """Convert texts to padded integer sequences."""
        sequences = []
        for text in texts:
            tokens = self.clean_text(text).split()
            seq = [self.word2idx.get(t, 1) for t in tokens]  # 1 = <UNK>
            # Truncate or pad
            if len(seq) >= self.max_seq_length:
                seq = seq[: self.max_seq_length]
            else:
                seq = seq + [0] * (self.max_seq_length - len(seq))
            sequences.append(seq)
        return np.array(sequences, dtype=np.int64)

    def text_to_sequence_single(self, text):
        """Convert a single text string to a padded sequence tensor."""
        tokens = self.clean_text(text).split()
        seq = [self.word2idx.get(t, 1) for t in tokens]
        if len(seq) >= self.max_seq_length:
            seq = seq[: self.max_seq_length]
        else:
            seq = seq + [0] * (self.max_seq_length - len(seq))
        return torch.tensor([seq], dtype=torch.long)
