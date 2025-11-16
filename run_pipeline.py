from __future__ import annotations
import os, json, random
from typing import List

from src.cli import build_arg_parser
import src.config as CFG
from src.io_data import train_val_split_stream
from src.bpe_trainer import train_bpe
from src.bpe_tokenizer import BPETokenizer
from src.eval_metrics import compression_ratio, roundtrip_accuracy
from src.autotune import autotune
from src.utils import get_logger, save_json

logger = get_logger()


def main():
    args = build_arg_parser().parse_args()
    data_path = args.data_path
    CFG.TEXT_COLUMN = args.text_column
    CFG.VOCAB_TARGET = args.vocab_target
    CFG.MAX_MERGE_STEPS = args.max_merge_steps
    CFG.TOKEN_GRANULARITY = args.granularity
    if getattr(args, 'ratio_metric', None):
        CFG.RATIO_METRIC = args.ratio_metric
    # Optional overrides from CLI
    if getattr(args, 'bucket_cap', None) is not None:
        CFG.BUCKET_CAP = None if args.bucket_cap == 0 else args.bucket_cap
    if args.fast_train:
        os.environ["BPE_FAST_TRAIN"] = "1"

    logger.info(f"Loading and cleaning dataset: {data_path}")

    train_lines: List[str] = []
    val_lines: List[str] = []
    for train_batch, val_batch in train_val_split_stream(data_path, val_ratio=0.05, text_column=CFG.TEXT_COLUMN, batch_size=100_000):
        train_lines.extend(train_batch)
        if len(val_lines) < args.val_size:
            need = args.val_size - len(val_lines)
            val_lines.extend(val_batch[:need])
        if len(val_lines) >= args.val_size:
            break

    logger.info(f"Collected train={len(train_lines)} lines; val={len(val_lines)} lines")

    # Train
    artifacts = train_bpe(train_lines, vocab_target=CFG.VOCAB_TARGET, max_merge_steps=CFG.MAX_MERGE_STEPS)
    artifacts.save(CFG.TOKENIZER_DIR)

    # Evaluate
    tok = BPETokenizer(CFG.TOKENIZER_DIR)
    ratio = compression_ratio(val_lines, tok)
    acc, mismatches = roundtrip_accuracy(val_lines, tok, sample=min(2000, len(val_lines)))

    logger.info(f"Initial metrics: vocab={len(tok.vocab)} ratio={ratio:.3f} roundtrip_acc={acc:.3f}")

    summary = {
        "vocab_size": len(tok.vocab),
        "compression_ratio": ratio,
        "roundtrip_accuracy": acc,
    }

    if CFG.AUTOTUNE_ENABLED:
        if not (len(tok.vocab) > 5000 and ratio >= CFG.RATIO_TARGET):
            logger.info("Constraints not met; running autotune")
            res = autotune(train_lines, val_lines)
            logger.info(f"Autotune result: {res}")
            tok = BPETokenizer(CFG.TOKENIZER_DIR)
            ratio = compression_ratio(val_lines, tok)
            acc, mismatches = roundtrip_accuracy(val_lines, tok, sample=min(2000, len(val_lines)))
            summary = {
                "vocab_size": len(tok.vocab),
                "compression_ratio": ratio,
                "roundtrip_accuracy": acc,
            }

    os.makedirs(CFG.OUTPUT_DIR, exist_ok=True)
    # Save preview
    preview_path = os.path.join(CFG.OUTPUT_DIR, 'preview.txt')
    with open(preview_path, 'w', encoding='utf-8') as f:
        for s in val_lines[:100]:
            ids = tok.encode(s)
            f.write(s + "\n")
            f.write(" ".join(map(str, ids)) + "\n\n")
    # Save metrics
    metrics_path = os.path.join(CFG.OUTPUT_DIR, 'metrics.json')
    save_json(metrics_path, summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
