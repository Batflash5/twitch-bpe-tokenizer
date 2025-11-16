from __future__ import annotations
import math, random
from typing import List, Dict, Tuple

from . import config as CFG
from .bpe_tokenizer import BPETokenizer

def _token_frequencies(lines: List[str], tokenizer: BPETokenizer) -> Dict[int,int]:
    freq: Dict[int,int] = {}
    for s in lines:
        ids = tokenizer.encode(s)
        for i in ids:
            freq[i] = freq.get(i,0) + 1
    return freq

def entropy_ratio(lines: List[str], tokenizer: BPETokenizer) -> float:
    raw_bytes = sum(len(s.encode('utf-8')) for s in lines)
    freq = _token_frequencies(lines, tokenizer)
    total = sum(freq.values())
    if total == 0:
        return 0.0
    # Ideal entropy bits
    import math
    H = 0.0
    for c in freq.values():
        p = c / total
        H += -p * math.log2(p)
    tokenized_bits = total * H
    tokenized_bytes = max(1, math.ceil(tokenized_bits / 8))
    return raw_bytes / tokenized_bytes if tokenized_bytes else 0.0

def huffman_ratio(lines: List[str], tokenizer: BPETokenizer) -> float:
    raw_bytes = sum(len(s.encode('utf-8')) for s in lines)
    freq = _token_frequencies(lines, tokenizer)
    total = sum(freq.values())
    if total == 0:
        return 0.0
    import math
    bits = 0
    for c in freq.values():
        p = c / total
        # integer length approximation
        L = max(1, math.ceil(-math.log2(p)))
        bits += c * L
    tokenized_bytes = max(1, math.ceil(bits / 8))
    return raw_bytes / tokenized_bytes if tokenized_bytes else 0.0


def compression_ratio(lines: List[str], tokenizer: BPETokenizer) -> float:
    mode = getattr(CFG, 'RATIO_METRIC', 'fixed')
    if mode == 'entropy':
        return entropy_ratio(lines, tokenizer)
    if mode == 'huffman':
        return huffman_ratio(lines, tokenizer)
    # default fixed-length
    raw_bytes = sum(len(s.encode('utf-8')) for s in lines)
    total_tokens = 0
    for s in lines:
        ids = tokenizer.encode(s)
        total_tokens += len(ids)
    V = len(tokenizer.vocab)
    bits_per_token = math.ceil(math.log2(max(V,1)))
    tokenized_bits = total_tokens * bits_per_token
    tokenized_bytes = math.ceil(tokenized_bits / 8)
    if tokenized_bytes == 0:
        return 0.0
    return raw_bytes / tokenized_bytes


def roundtrip_accuracy(lines: List[str], tokenizer: BPETokenizer, sample: int = 1000) -> Tuple[float, List[Tuple[str,str]]]:
    sample_lines = lines if len(lines) <= sample else random.sample(lines, sample)
    mismatches: List[Tuple[str,str]] = []
    match = 0
    for s in sample_lines:
        decoded = tokenizer.decode(tokenizer.encode(s))
        if decoded == s:
            match += 1
        else:
            mismatches.append((s, decoded))
    acc = match / len(sample_lines) if sample_lines else 0.0
    return acc, mismatches

