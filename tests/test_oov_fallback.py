from __future__ import annotations

from src.bpe_trainer import train_bpe
from src.bpe_tokenizer import BPETokenizer


def test_oov_byte_fallback(tmp_path):
    # Train on limited corpus so some characters absent from merged vocab remain byte-level
    corpus = ["abc!!!", "def???"]
    art = train_bpe(corpus, vocab_target=400)
    tok_dir = tmp_path / "tok"
    art.save(str(tok_dir))
    tok = BPETokenizer(str(tok_dir))
    unseen = "xyz@@@"  # likely not merged composite beyond bytes
    ids = tok.encode(unseen)
    assert isinstance(ids, list) and all(isinstance(i, int) for i in ids)
    decoded = tok.decode(ids)
    assert decoded == unseen  # byte fallback should preserve exact string
