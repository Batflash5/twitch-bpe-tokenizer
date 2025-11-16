from __future__ import annotations

from src.bpe_trainer import train_bpe
from src.bpe_tokenizer import BPETokenizer


def test_roundtrip_accuracy_minimum():
    lines = [
        "PogChamp this stream is amazing!!!",
        "<URL> <USER> WOW!!!!",
        "kekw kekw KEKW kekw",
        "lolololol haha!!!??!!",
    ]
    art = train_bpe(lines, vocab_target=600)
    art.save('tokenizer')
    tok = BPETokenizer('tokenizer')
    matches = 0
    for s in lines:
        dec = tok.decode(tok.encode(s))
        if dec == s:
            matches += 1
    assert matches / len(lines) >= 0.95
