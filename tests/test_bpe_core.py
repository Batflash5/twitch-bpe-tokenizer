from __future__ import annotations
import json

from src.bpe_trainer import train_bpe


def test_pair_count_and_merge_sequence():
    lines = [
        "aaaa aa",
        "aa aa aaaa",
    ]
    art = train_bpe(lines, vocab_target=300)
    # The first merge should be <b:61><b:61> for 'a' 'a' (0x61)
    first_merge = art.merges[0]
    assert first_merge[0] == '<b:61>' and first_merge[1] == '<b:61>'
    # Ensure merges produced larger vocab
    assert len(art.vocab) > 260
