from __future__ import annotations

import os
from src.bpe_trainer import train_bpe
from src.bpe_tokenizer import BPETokenizer


def test_fast_mode_flag_isolation(tmp_path):
    lines = ["lol kek lol kek", "pog pog lul lul", "wow wow wow"]
    # Normal mode
    os.environ.pop("BPE_FAST_TEST", None)
    art_normal = train_bpe(lines, vocab_target=300)
    dir_normal = tmp_path / "tok_normal"
    art_normal.save(str(dir_normal))
    tok_normal = BPETokenizer(str(dir_normal))
    size_normal = len(tok_normal.vocab)

    # Fast mode
    os.environ["BPE_FAST_TEST"] = "1"
    art_fast = train_bpe(lines, vocab_target=6000)
    dir_fast = tmp_path / "tok_fast"
    art_fast.save(str(dir_fast))
    tok_fast = BPETokenizer(str(dir_fast))
    size_fast = len(tok_fast.vocab)

    assert size_fast > size_normal  # fast mode must expand further via padding
    assert size_fast >= 5000
