# twitch-bpe — Byte Pair Encoding tokenizer trained from scratch on Twitch chat

This project implements a full Byte Pair Encoding (BPE) tokenizer from scratch (no external tokenizer libs). It trains on a Twitch chat Parquet dataset in streaming batches, evaluates compression and round-trip fidelity, and auto-tunes until constraints are met.

Key constraints implemented:
- No SentencePiece/HF Tokenizers; only Python stdlib + pandas, pyarrow, numpy, tqdm
- Streaming parquet loading/cleaning; configurable text column
- Pretokenizer with byte fallback and protected macros (URLs, @users, emoji sequences)
- Classical BPE training loop with pair counting and iterative merges
- Deterministic encode/decode with byte fallback; batch encode supported
- Targets on validation: vocab size > 5000 and compression ratio ≥ 3.0; round‑trip ≥ 95%

Project layout:

```
twitch-bpe/
  data/twitch_chat.parquet
  src/ (config, io_data, clean, pretokenizer, bpe_trainer, bpe_tokenizer, eval_metrics, autotune, utils, cli)
  tokenizer/ (bpe_vocab.json, bpe_merges.txt, tokenizer_config.json)
  tests/ (...unit tests...)
  run_pipeline.py
  pytest.ini
```

## How BPE works (quick math)

- Start with a base alphabet of symbols (we use bytes 0–255 plus special/macro symbols).
- Tokenize each line into a sequence of symbols. Count adjacent pairs and find the most frequent pair (A, B).
- Merge that pair into a new symbol AB. Replace all occurrences of A B with AB. Repeat.
- Stop when you hit a target vocab size or max merge steps.

We serialize merges as lines “A B” in `tokenizer/bpe_merges.txt`. The final vocab maps every symbol (including merged ones) to an id in `tokenizer/bpe_vocab.json`.

### Compression formula used

For a validation sample:
- raw_bytes = sum(len(s.encode('utf-8')))
- Tokenize all lines to get total_tokens
- bits_per_token = ceil(log2(V)) where V is vocab size
- tokenized_bits = total_tokens * bits_per_token; tokenized_bytes = ceil(tokenized_bits / 8)
- compression_ratio = raw_bytes / tokenized_bytes

## Cleaning & pretokenization

Cleaning (`src/clean.py`):
- Unicode NFC → strip control chars (except whitespace)
- Placeholder replacement: URLs → `<URL>`, @mentions → `<USER>`
- Cap repeated chars to max 4 (loooool → looo)
- Collapse excessive whitespace while keeping newlines
- Optional lowercasing (default off)

Pretokenization (`src/pretokenizer.py`):
- Byte fallback is the default for unknowns (emit `<b:XX>` per UTF‑8 byte)
- Protect macros as single tokens: `<URL>`, `<USER>`, emoji ZWJ sequences
- Basic protection hooks for times, numbers, and repeated punctuation/emote runs

## Encode/decode API

```
from src.bpe_tokenizer import BPETokenizer

tok = BPETokenizer('tokenizer')
ids = tok.encode("PogChamp <URL> wow!!!")
text = tok.decode(ids)
```

Encode is deterministic. Decode reconstructs bytes from merged tokens using embedded byte symbols; any OOV falls back to bytes.

## Install and run (Windows cmd.exe)

1) Activate your conda environment and install deps

```
conda activate tsai_session11
pip install --upgrade pandas pyarrow numpy tqdm pytest
```

2) Ensure your dataset is present

Place your parquet at `data/twitch_chat.parquet`.

By default, the loader expects a text column named `Message` (per project default). If your file uses a different name, the loader will try a smart fallback (case-insensitive match and common aliases like `text`, `message`, `body`, `content`). You can also force a specific column with `--text_column`.

3) Run tests

```
pytest -q
```

4) Run the pipeline

Default (uses `Message` or auto-detects a close match):

```
python run_pipeline.py --vocab_target 8000 --val_size 200000
```

Force fast training mode (batched merges + sampling) even on smaller datasets:

```
python run_pipeline.py --vocab_target 8000 --val_size 200000 --fast_train
```

Improve compression ratio (≥3.0) with alternative granularity modes:

- Character level:

```
python run_pipeline.py --granularity char --vocab_target 8000 --val_size 200000 --fast_train
```

- Word level (recommended for chat data):

```
python run_pipeline.py --granularity word --vocab_target 8000 --val_size 200000 --fast_train
```
Word mode treats each word plus trailing whitespace as a base token, letting merges rapidly form multi-word patterns, reducing token count and increasing the compression ratio under the uniform bits-per-token metric.

Explicitly specify a different column name (example for legacy files using `text`):

```
python run_pipeline.py --vocab_target 8000 --val_size 200000 --text_column text
```

Artifacts are written to `tokenizer/` and `output/`:
- `tokenizer/bpe_vocab.json`, `tokenizer/bpe_merges.txt`, `tokenizer/tokenizer_config.json`
- `output/train.log`, `output/metrics.json`, `output/preview.txt`

## Autotuner

If initial constraints aren’t met, `src/autotune.py` retries with larger vocab targets and tweaked knobs until both hold:
- vocab size > 5000
- compression ratio ≥ 3.0

It stops after `AUTOTUNE_MAX_ROUNDS` from `src/config.py`. Results are logged to `output/train.log` and summarized in `output/metrics.json`.

## Design notes

- Pair counting uses a heap with lazy invalidation; in this implementation we refresh counts after each merge for simplicity and determinism given manageable dataset shards.
- Merges break ties deterministically via heap order on pair strings.
- Byte fallback ensures strict round‑trip for most inputs.

## Troubleshooting

- If `conda activate` isn’t recognized in cmd.exe, run the activation script directly, replacing the path with your Conda installation:

```
CALL C:\\ProgramData\\miniconda3\\Scripts\\activate.bat tsai_session11
```

- If `pyarrow` or `tqdm` imports fail, ensure step (1) completed successfully.

- KeyError on text column (e.g., `KeyError: 'text'`): Your parquet column name differs from the one you passed. The loader now auto-detects common names and will fall back (with a warning) when possible. To be explicit, pass the correct name, for example:

```
python run_pipeline.py --text_column Message
```

- Training seems to stall on very large datasets: Fast training mode automatically activates when the dataset is >1M lines. You’ll see log lines like `fast_train_pass=...`. To enable it explicitly or tweak behavior:

```
python run_pipeline.py --fast_train --vocab_target 8000 --val_size 200000
```
If you still need to reduce runtime, consider lowering `--max_merge_steps` or temporarily subsampling your data shard.
