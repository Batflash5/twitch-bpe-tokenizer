from __future__ import annotations

import os

from src.bpe_trainer import train_bpe


def test_merge_tie_break_determinism(tmp_path):
    # Construct corpus where 'ab' and 'ac' occur equally often; lexicographic tie-break should favor 'ab'
    # Use no spaces to avoid space-byte pairs dominating counts
    lines = [
        "abacabacabacabac" * 5,
        "acabacabacabacab" * 5,
    ]
    os.environ["BPE_FAST_TEST"] = "0"  # use normal mode for real tie-break check
    art = train_bpe(lines, vocab_target=270)  # 256 bytes + specials + a few merges
    # Confirm 'ab' merged before 'ac' when both frequent: scan merges list for first occurrences
    first_ab_index = None
    first_ac_index = None
    for idx, (l, r) in enumerate(art.merges):
        if l == '<b:61>' and r == '<b:62>' and first_ab_index is None:
            first_ab_index = idx
        if l == '<b:61>' and r == '<b:63>' and first_ac_index is None:
            first_ac_index = idx
        if first_ab_index is not None and first_ac_index is not None:
            break
    assert first_ab_index is not None
    assert first_ac_index is not None
    assert first_ab_index < first_ac_index  # lexicographic tie-break 'ab' before 'ac'

    # Training twice should yield the same first 10 merges
    art2 = train_bpe(lines, vocab_target=270)
    assert art.merges[:10] == art2.merges[:10]
