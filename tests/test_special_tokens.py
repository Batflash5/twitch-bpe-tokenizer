from __future__ import annotations

from src.bpe_trainer import train_bpe
from src.bpe_tokenizer import BPETokenizer


def test_special_token_ids(tmp_path):
    # Minimal lines; fast mode to speed up
    lines = ["hello world!!!", "<URL> <USER>"]
    import os
    os.environ["BPE_FAST_TEST"] = "1"
    art = train_bpe(lines, vocab_target=1000)
    tok_dir = tmp_path / "tok"
    art.save(str(tok_dir))
    tok = BPETokenizer(str(tok_dir))
    assert tok.vocab.get("<PAD>") == 0
    assert tok.vocab.get("<UNK>") == 1
    assert tok.vocab.get("<BOS>") == 2
    assert tok.vocab.get("<EOS>") == 3
