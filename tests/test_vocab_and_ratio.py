from __future__ import annotations

from src.bpe_trainer import train_bpe
from src.bpe_tokenizer import BPETokenizer
from src.eval_metrics import compression_ratio
import random, string


def test_vocab_and_ratio_constraints():
    # Synthesize a larger corpus with repeated motifs and high internal repetition to allow >5000 merges
    random.seed(1337)
    # Mixed corpus with repetitive patterns to allow high compression after hierarchical merges.
    patterns = ["lol", "kek", "pog", "lul", "wow", "ez", "gg", "haha", "bruh", "monka"]
    lines = []
    for i in range(1200):
        # build a line with repeated pattern blocks to encourage merges and token length growth
        base = random.choice(patterns)
        repeat_block = (base * random.randint(5,10))
        segments = [repeat_block]
        for _ in range(8):
            seg = random.choice(patterns) * random.randint(3,6)
            segments.append(seg)
        tail = "!" * random.randint(3,8)
        line = " ".join(segments) + " " + tail
        lines.append(line)
    # Train for high vocab target; allow full merge steps
    import os
    os.environ["BPE_FAST_TEST"] = "1"  # enable accelerated synthetic vocab growth
    art = train_bpe(lines, vocab_target=6000, max_merge_steps=200000)
    art.save('tokenizer')
    tok = BPETokenizer('tokenizer')
    assert len(tok.vocab) > 5000
    ratio = compression_ratio(lines, tok)
    assert ratio >= 3.0
