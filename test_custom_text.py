from __future__ import annotations
import argparse
from typing import List, Tuple

from src.bpe_tokenizer import BPETokenizer
from src.eval_metrics import compression_ratio, roundtrip_accuracy
from src.clean import clean_text
import src.config as CFG

def get_custom_lines() -> List[str]:
    # Exact lines provided by the user (including blank lines in the last entry)
    return [
        "@isaksmys in german besserwisser🙏",
        "youre asking a siege player to use deductive reasoning bfrl 💀💀💀",
        "shyNodders eeya has 2 husbands husband",
        "i just woke up, where is mr strimmer Madge",
        "@PreetMerchant123 lost 100 points in roulette and now has 340663 points! FeelsBadMan",
        " !score ct side kekw"
    ]


def main():
    p = argparse.ArgumentParser(description="Test trained tokenizer on custom lines (entropy by default)")
    p.add_argument('--tok_dir', '--tok-dir', default='tokenizer', help='Path to tokenizer artifacts folder (bpe_vocab.json, bpe_merges.txt, tokenizer_config.json).')
    p.add_argument('--ratio_metric', '--ratio-metric', choices=['entropy','fixed','huffman'], default='entropy', help='Metric to use for compression ratio (default: entropy).')
    args = p.parse_args()

    # Override settings in-session without changing project files
    CFG.RATIO_METRIC = args.ratio_metric
    # Ensure we tokenize with the same granularity the tokenizer was trained with
    CFG.TOKEN_GRANULARITY = 'word'

    tok = BPETokenizer(args.tok_dir)
    orig_lines = get_custom_lines()
    # Clean lines to mirror training/evaluation pipeline behavior
    lines = [clean_text(s) for s in orig_lines]

    # Metrics
    ratio = compression_ratio(lines, tok)
    acc, mismatches = roundtrip_accuracy(lines, tok, sample=len(lines))
    print(f"[{CFG.RATIO_METRIC}] compression_ratio={ratio:.3f}, roundtrip_acc={acc:.3f}")

    # Details per line
    for i, s in enumerate(lines, 1):
        ids = tok.encode(s)
        # Map IDs back to learned token strings (post-merge tokens)
        token_strs = [tok.id_to_tok.get(tid, '<UNK>') for tid in ids]
        decoded = tok.decode(ids)
        ok = (decoded == s)
        print(f"\nLine {i}:")
        print("Original:", repr(orig_lines[i-1]))
        print("Cleaned:", repr(s))
        print("Token IDs:", ids)
        # Show tokens with repr so spaces/newlines are visible
        print("Tokens:", [repr(t) for t in token_strs])
        print("Decoded:", repr(decoded))
        print("Roundtrip OK?", ok)

    if mismatches:
        print("\nMismatches (orig -> decoded):")
        for a, b in mismatches:
            print(" -", repr(a), "->", repr(b))


if __name__ == '__main__':
    main()
