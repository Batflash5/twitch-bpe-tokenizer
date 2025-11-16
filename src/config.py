"""Project configuration defaults.
Adjust via CLI args in run_pipeline or by editing constants here.
"""
from __future__ import annotations

# Data
DATA_PATH = "data/twitch_chat.parquet"
# Default name of the text column in the input Parquet file.
# Renamed per user request from 'text' to 'Message'. Use --text_column to override.
TEXT_COLUMN = "Message"

# Cleaning
LOWERCASE = False
MAX_REPEAT_CHARS = 4
PLACEHOLDERS = {"URL": "<URL>", "USER": "<USER>"}
PROTECT_REGEX = {
    "url": r"https?://\S+",
    "user": r"@[A-Za-z0-9_]+",
    "time": r"\b\d{1,2}:\d{2}\b",
    "number": r"\b\d+(?:\.\d+)?\b",
    # Simple emote pattern; more may be caught via cleaning/pretokenizer heuristics
    "emote": r"(?:(?:[A-Za-z]+){2,}[A-Z]{2,}|[A-Za-z]+(?:LOL|KEKW|LUL|OMEGA)\b)",
}

# BPE training
VOCAB_TARGET = 48000
MAX_MERGE_STEPS = 200000  # upper bound; stop early if target met

# Evaluation
VAL_SAMPLE_SIZE = 200_000  # lines
# Aim a little higher than 3.0 to ensure validation clears the threshold
RATIO_TARGET = 3.06
# Ratio metric mode: 'fixed' (uniform code length per token),
# 'entropy' (ideal lower bound), or 'huffman' (integer code lengths)
RATIO_METRIC = 'entropy'
# Bucket cap for fast training batch trimming. If not None, trainer limits vocab
# growth within a pass to this cap to avoid overshooting desired bucket.
BUCKET_CAP = 48000
ROUNDTRIP_TARGET = 0.95

# Autotune
AUTOTUNE_MAX_ROUNDS = 5
# Global switch to enable/disable autotune logic in pipeline.
AUTOTUNE_ENABLED = False

# Reproducibility
SEED = 1337

# I/O and caching
CACHE_DIR = "data/cache"
OUTPUT_DIR = "output"
TOKENIZER_DIR = "tokenizer"

# Granularity modes: 'byte' (default), 'char', 'word'
TOKEN_GRANULARITY = 'byte'

# Special tokens with fixed ids (0..3)
SPECIAL_TOKENS = ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]
PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3
