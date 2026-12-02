"""
Character-Level BiLSTM Diacritizer for Arabic Text.

Architecture:
  - Input: Undiacritized character sequence (Arabic letters and spaces)
  - Character Embedding (vocab_size ~ 39, embed_dim = 128)
  - 2-layer Bidirectional LSTM (hidden_size = 256, output = 512)
  - Linear classification head -> 15 diacritic classes (0 = none, 1..14 = Tashkeela classes)

Follows Fadel et al. (2019) Tashkeela character baseline specifications.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

# Default canonical constants from Fadel et al. (2019)
DEFAULT_ARABIC_LETTERS = list("ءآأؤإئابةتثجحخدذرزسشصضطظعغفقكلمنهوىي")
DEFAULT_CLASSES_LIST = [
    "َ", "ً", "ُ", "ٌ", "ِ", "ٍ", "ْ", "ّ", "َّ", "ًّ", "ُّ", "ٌّ", "ِّ", "ٍّ"
]


class CharVocab:
    """Vocabulary mapping Arabic characters to token IDs."""

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    SPACE_TOKEN = " "

    PAD_IDX = 0
    UNK_IDX = 1
    SPACE_IDX = 2

    def __init__(self, arabic_letters: Optional[List[str]] = None):
        self.arabic_letters = list(arabic_letters) if arabic_letters else list(DEFAULT_ARABIC_LETTERS)
        self.char2id: Dict[str, int] = {
            self.PAD_TOKEN: self.PAD_IDX,
            self.UNK_TOKEN: self.UNK_IDX,
            self.SPACE_TOKEN: self.SPACE_IDX,
        }
        for idx, char in enumerate(self.arabic_letters):
            self.char2id[char] = idx + 3

        self.id2char: Dict[int, str] = {idx: ch for ch, idx in self.char2id.items()}
        self.vocab_size = len(self.char2id)

    def encode(self, text: str) -> List[int]:
        """Encodes string into character token IDs."""
        return [self.char2id.get(ch, self.UNK_IDX) for ch in text]

    def decode(self, ids: List[int]) -> str:
        """Decodes token IDs into string."""
        return "".join([self.id2char.get(i, self.UNK_TOKEN) for i in ids])

    def __len__(self) -> int:
        return self.vocab_size


class DiacriticVocab:
    """Mapping between diacritic combinations and target class IDs."""

    def __init__(self, classes_list: Optional[List[str]] = None):
        self.classes = list(classes_list) if classes_list else list(DEFAULT_CLASSES_LIST)
        # Class 0 = None, Classes 1..len(classes) = diacritics
        self.num_classes = len(self.classes) + 1
        self.id2diac: Dict[int, str] = {0: ""}
        self.diac2id: Dict[str, int] = {"": 0}

        for idx, diac in enumerate(self.classes):
            cls_id = idx + 1
            self.id2diac[cls_id] = diac
            self.diac2id[diac] = cls_id

    def __len__(self) -> int:
        return self.num_classes


def load_canonical_vocabs(constants_dir: Optional[Union[str, Path]] = None) -> Tuple[CharVocab, DiacriticVocab]:
    """Loads CharVocab and DiacriticVocab from pickle files if available."""
    letters = None
    classes = None
    if constants_dir is not None:
        cd = Path(constants_dir)
        let_p = cd / "ARABIC_LETTERS_LIST.pickle"
        cls_p = cd / "CLASSES_LIST.pickle"
        if let_p.exists():
            with open(let_p, "rb") as f:
                letters = pickle.load(f)
        if cls_p.exists():
            with open(cls_p, "rb") as f:
                classes = pickle.load(f)

    char_vocab = CharVocab(arabic_letters=letters)
    diac_vocab = DiacriticVocab(classes_list=classes)
    return char_vocab, diac_vocab


class CharDiacritizer(nn.Module):
    """
    Character-Level Bidirectional LSTM for Arabic Diacritization.

    Predicts a categorical distribution over 15 diacritic classes for each character.
    """

    def __init__(
        self,
        vocab_size: int = 39,
        num_classes: int = 15,
        embed_dim: int = 128,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.pad_idx = pad_idx

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass.
        Args:
            input_ids: [batch_size, seq_len] tensor of character token IDs.
            lengths: Optional [batch_size] tensor of sequence lengths.
        Returns:
            logits: [batch_size, seq_len, num_classes]
        """
        # [B, T, E]
        emb = self.embedding(input_ids)
        emb = self.dropout(emb)

        if lengths is not None:
            # Packed sequence for efficient computation on CPU
            lengths_cpu = lengths.cpu().to(torch.int64)
            packed = nn.utils.rnn.pack_padded_sequence(
                emb, lengths_cpu, batch_first=True, enforce_sorted=False
            )
            out_packed, _ = self.lstm(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(
                out_packed, batch_first=True, total_length=input_ids.size(1)
            )
        else:
            out, _ = self.lstm(emb)

        out = self.dropout(out)
        # [B, T, num_classes]
        logits = self.classifier(out)
        return logits

    @torch.no_grad()
    def predict_line(
        self,
        undiac_line: str,
        char_vocab: CharVocab,
        diac_vocab: DiacriticVocab,
        device: torch.device = torch.device("cpu"),
    ) -> str:
        """
        Predicts diacritics for an undiacritized line and returns the diacritized Arabic string.
        """
        self.eval()
        if not undiac_line:
            return ""

        input_ids = torch.tensor([char_vocab.encode(undiac_line)], dtype=torch.long, device=device)
        lengths = torch.tensor([len(undiac_line)], dtype=torch.long, device=device)

        logits = self.forward(input_ids, lengths=lengths)  # [1, T, C]
        preds = torch.argmax(logits[0], dim=-1).cpu().tolist()  # [T]

        # Reconstruct diacritized text
        result_chars = []
        for ch, pred_cls in zip(undiac_line, preds):
            result_chars.append(ch)
            if ch in char_vocab.arabic_letters and pred_cls > 0:
                result_chars.append(diac_vocab.id2diac.get(pred_cls, ""))

        return "".join(result_chars)
