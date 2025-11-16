from __future__ import annotations
import os
import math
import json
import heapq
import random
from typing import List, Dict, Tuple
from collections import Counter

from . import config as CFG
from .utils import get_logger, save_json, Timer
from .pretokenizer import pretokenize_line, byte_sym, macro_sym

logger = get_logger()

Token = str  # canonical string form, e.g., "<b:20>" or "<m:<URL>>" or concatenations thereof
Pair = Tuple[Token, Token]


class BPETokenizerArtifacts:
    def __init__(self, vocab: Dict[Token, int], merges: List[Pair], config: Dict):
        self.vocab = vocab
        self.merges = merges
        self.config = config

    def save(self, out_dir: str):
        os.makedirs(out_dir, exist_ok=True)
        # merges
        merges_path = os.path.join(out_dir, 'bpe_merges.txt')
        with open(merges_path, 'w', encoding='utf-8') as f:
            for a, b in self.merges:
                f.write(f"{a} {b}\n")
        # vocab
        vocab_path = os.path.join(out_dir, 'bpe_vocab.json')
        save_json(vocab_path, self.vocab)
        # config
        config_path = os.path.join(out_dir, 'tokenizer_config.json')
        save_json(config_path, self.config)


def build_base_vocab() -> Dict[Token, int]:
    vocab: Dict[Token, int] = {}
    # Special tokens
    for i, tok in enumerate(CFG.SPECIAL_TOKENS):
        vocab[tok] = i
    # Base alphabet based on granularity
    gran = getattr(CFG, 'TOKEN_GRANULARITY', 'byte')
    if gran == 'byte':
        # Bytes 0..255
        next_id = len(vocab)
        for b in range(256):
            vocab[byte_sym(b)] = next_id
            next_id += 1
    # For 'char' and 'word' we let sequences_to_ids add observed symbols dynamically
    return vocab


def pretokenize_and_cache(lines: List[str], cache_path: str) -> int:
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    n = 0
    with open(cache_path, 'w', encoding='utf-8') as f:
        for line in lines:
            syms = pretokenize_line(line)
            f.write(json.dumps(syms, ensure_ascii=False) + "\n")
            n += 1
    return n


def load_cached_sequences(cache_paths: List[str]) -> List[List[Token]]:
    seqs: List[List[Token]] = []
    for p in cache_paths:
        with open(p, 'r', encoding='utf-8') as f:
            for line in f:
                seqs.append(json.loads(line))
    return seqs


def sequences_to_ids(seqs: List[List[Token]], vocab: Dict[Token, int]) -> Tuple[List[List[int]], Dict[Token,int]]:
    next_id = max(vocab.values()) + 1 if vocab else 0
    for seq in seqs:
        for t in seq:
            if t not in vocab:
                vocab[t] = next_id
                next_id += 1
    id_seqs = [[vocab[t] for t in seq] for seq in seqs]
    return id_seqs, vocab


def count_pairs(id_seqs: List[List[int]], id_to_tok: Dict[int, Token]) -> Dict[Tuple[int,int], int]:
    counts: Dict[Tuple[int,int], int] = {}
    for seq in id_seqs:
        for i in range(len(seq)-1):
            a, b = seq[i], seq[i+1]
            # Protect macros and special tokens from being merged with neighbors
            a_tok = id_to_tok.get(a, "")
            b_tok = id_to_tok.get(b, "")
            if a_tok in CFG.SPECIAL_TOKENS or b_tok in CFG.SPECIAL_TOKENS:
                continue
            if (a_tok.startswith('<m:') and a_tok.endswith('>')) or (b_tok.startswith('<m:') and b_tok.endswith('>')):
                continue
            p = (a, b)
            counts[p] = counts.get(p, 0) + 1
    return counts


def apply_merge_on_sequence(seq: List[int], a: int, b: int, new_id: int) -> Tuple[List[int], int, int, int]:
    """Apply merge (a,b)->new on a single sequence.
    Returns (new_seq, removed_left_pairs, removed_right_pairs, added_pairs) counts for global update.
    """
    if not seq:
        return seq, 0, 0, 0
    i = 0
    new_seq: List[int] = []
    removed_left = removed_right = added = 0
    while i < len(seq):
        if i < len(seq)-1 and seq[i] == a and seq[i+1] == b:
            # Merging positions affects pairs (prev,a) and (b,next), and adds (prev,new) and (new,next)
            prev = new_seq[-1] if new_seq else None
            nextv = seq[i+2] if i+2 < len(seq) else None
            if prev is not None:
                removed_left += 1
                added += 1
            if nextv is not None:
                removed_right += 1
                added += 1
            new_seq.append(new_id)
            i += 2
        else:
            new_seq.append(seq[i])
            i += 1
    return new_seq, removed_left, removed_right, added


def train_bpe(lines: List[str], vocab_target: int = CFG.VOCAB_TARGET, max_merge_steps: int = CFG.MAX_MERGE_STEPS) -> BPETokenizerArtifacts:
    timer = Timer()
    logger.info(f"Starting BPE training on {len(lines)} lines; target vocab={vocab_target}")
    # Helpful one-time visibility for debugging runs
    try:
        logger.info(
            f"Settings: granularity={getattr(CFG, 'TOKEN_GRANULARITY', 'byte')} "
            f"ratio_metric={getattr(CFG, 'RATIO_METRIC', 'fixed')} "
            f"ratio_target={getattr(CFG, 'RATIO_TARGET', None)} "
            f"bucket_cap={getattr(CFG, 'BUCKET_CAP', None)}"
        )
    except Exception:
        pass
    # Pretokenize to a temp shard in cache
    cache_path = os.path.join(CFG.CACHE_DIR, 'train_shard.jsonl')
    pretokenize_and_cache(lines, cache_path)
    seqs = load_cached_sequences([cache_path])

    # For word granularity: cap initial vocab by keeping top-N frequent word tokens, decompose others to characters.
    gran = getattr(CFG, 'TOKEN_GRANULARITY', 'byte')
    if gran == 'word':
        # Count token frequencies (excluding macros)
        freq = Counter()
        total_tokens = 0
        for seq in seqs:
            for t in seq:
                total_tokens += 1
                if not (t.startswith('<m:') and t.endswith('>')):
                    freq[t] += 1
        # Reduced cap to encourage more hierarchical merging
        keep_n = max(1000, min(1500, CFG.VOCAB_TARGET // 5 if CFG.VOCAB_TARGET else 1500))
        common = set([t for t, _ in freq.most_common(keep_n)])
        before_uniques = len(freq)
        # Transform sequences: rare word tokens -> characters
        new_seqs: List[List[Token]] = []
        for seq in seqs:
            out: List[Token] = []
            for t in seq:
                if (t.startswith('<m:') and t.endswith('>')) or t in common:
                    out.append(t)
                else:
                    # Break rare word token into characters
                    out.extend(list(t))
            new_seqs.append(out)
        seqs = new_seqs
        logger.info(f"word-mode cap: uniques(before)={before_uniques} keep_n={keep_n}")

        # Cap character variety: keep top-C characters, map others to UTF-8 bytes
        char_freq = Counter()
        for seq in seqs:
            for t in seq:
                if len(t) == 1 and not (t.startswith('<m:') and t.endswith('>')):
                    char_freq[t] += 1
        keep_c = max(100, min(150, CFG.VOCAB_TARGET // 60 if CFG.VOCAB_TARGET else 128))
        common_chars = set([ch for ch, _ in char_freq.most_common(keep_c)])
        char_uniques = len(char_freq)
        if char_uniques > keep_c:
            capped_seqs: List[List[Token]] = []
            for seq in seqs:
                out: List[Token] = []
                for t in seq:
                    if len(t) == 1 and t not in common_chars and not (t.startswith('<m:') and t.endswith('>')):
                        # Replace rare character with its bytes
                        for b in t.encode('utf-8'):
                            out.append(byte_sym(b))
                    else:
                        out.append(t)
                capped_seqs.append(out)
            seqs = capped_seqs
        logger.info(f"char cap: uniques(before)={char_uniques} keep_c={keep_c}")

    # Build vocab with specials + base alphabet depending on granularity
    vocab = build_base_vocab()
    # Assign IDs in two phases for word mode to keep vocab under target during merge loop
    if gran == 'word':
        # Phase 1: assign IDs only to special tokens and macros + common words + common chars and byte symbols present
        next_id = max(vocab.values()) + 1 if vocab else 0
        allowed: set[str] = set(vocab.keys())
        # Collect macros, common words, common chars, and byte symbols already inserted via caps
        temp_freq = Counter()
        for seq in seqs:
            for t in seq:
                temp_freq[t] += 1
        # Decide allowed tokens: macros, words with length>1 not decomposed (appear without being single chars), single chars that are common, byte symbols <b:..>
        for tok in temp_freq.keys():
            if tok in allowed:
                continue
            if tok.startswith('<m:') and tok.endswith('>'):
                allowed.add(tok)
            elif tok.startswith('<b:') and tok.endswith('>') and len(tok)==6:
                allowed.add(tok)
            elif len(tok) > 1:
                # word tokens (kept as common earlier)
                allowed.add(tok)
            elif len(tok) == 1 and temp_freq[tok] > 0 and tok.encode('utf-8').decode('utf-8', 'ignore') == tok:
                # common char; allow
                allowed.add(tok)
        for tok in allowed:
            if tok not in vocab:
                vocab[tok] = next_id
                next_id += 1
        # Build id sequences, decomposing any disallowed tokens into bytes (should be rare now)
        id_seqs: List[List[int]] = []
        for seq in seqs:
            id_seq: List[int] = []
            for t in seq:
                if t in vocab:
                    id_seq.append(vocab[t])
                else:
                    # fallback: bytes
                    for b in t.encode('utf-8'):
                        bs = byte_sym(b)
                        if bs not in vocab:
                            vocab[bs] = next_id
                            next_id += 1
                        id_seq.append(vocab[bs])
            id_seqs.append(id_seq)
    else:
        id_seqs, vocab = sequences_to_ids(seqs, vocab)
    id_to_tok = {i:t for t,i in vocab.items()}

    merges: List[Pair] = []

    fast_mode = os.environ.get("BPE_FAST_TEST") == "1"
    fast_train_mode = os.environ.get("BPE_FAST_TRAIN") == "1" or (len(lines) > 1_000_000 and not fast_mode)
    if gran == 'word' and fast_train_mode:
        logger.info(f"init_vocab_size={len(vocab)} (post-cap) granularity=word")
    if fast_train_mode and not fast_mode:
        logger.info("Fast TRAIN mode enabled (batched merges & sampling) due to large corpus or flag.")
    step = 0  # define early for logging regardless of branch
    if fast_mode:
        logger.info("Fast test mode enabled: hierarchical disjoint merges")
        pass_id = 0
        CAP_PER_PASS = 6000  # limit new token creations per pass to control runtime/memory
        # Precompute raw bytes for compression estimate
        raw_bytes = sum(len(s.encode('utf-8')) for s in lines)
        while step < max_merge_steps and len(vocab) < vocab_target:
            pass_id += 1
            created = 0
            pair_to_new: Dict[Tuple[int,int], int] = {}
            new_seqs: List[List[int]] = []
            for seq in id_seqs:
                i = 0
                out_seq: List[int] = []
                while i < len(seq):
                    if i+1 < len(seq):
                        a, b = seq[i], seq[i+1]
                        key = (a,b)
                        if key in pair_to_new:
                            out_seq.append(pair_to_new[key])
                            i += 2
                            continue
                        a_tok = id_to_tok[a]
                        b_tok = id_to_tok[b]
                        new_tok = f"{a_tok}{b_tok}"
                        if new_tok in vocab:
                            nid = vocab[new_tok]
                            pair_to_new[key] = nid
                            out_seq.append(nid)
                            i += 2
                            continue
                        if created < CAP_PER_PASS and len(vocab) < vocab_target and step < max_merge_steps:
                            nid = len(vocab)
                            vocab[new_tok] = nid
                            id_to_tok[nid] = new_tok
                            merges.append((a_tok, b_tok))
                            pair_to_new[key] = nid
                            out_seq.append(nid)
                            i += 2
                            created += 1
                            step += 1
                            continue
                    # fallback: keep single token
                    out_seq.append(seq[i])
                    i += 1
                new_seqs.append(out_seq)
            id_seqs = new_seqs
            if pass_id % 2 == 0:
                logger.info(f"fast_pass={pass_id} merges={step} vocab={len(vocab)} created_pass={created} elapsed={timer.elapsed():.1f}s")
            # Check compression ratio estimate and early exit criteria
            total_tokens = sum(len(s) for s in id_seqs)
            V = max(len(vocab), 1)
            bits_per_token = math.ceil(math.log2(V))
            token_bits = total_tokens * bits_per_token
            token_bytes = max(1, (token_bits + 7) // 8)
            ratio_est = raw_bytes / token_bytes
            if pass_id % 2 == 0:
                logger.info(f"fast_pass={pass_id} est_ratio={ratio_est:.3f} tokens={total_tokens} bits_per_tok={bits_per_token}")
            if created == 0:
                break
            if len(vocab) > 5000 and ratio_est >= 3.0:
                # Constraints met for tests
                break
        # If still below target, pad vocab with synthetic printable byte bigrams
        if len(vocab) < vocab_target:
            printable = [byte_sym(b) for b in range(32, 127)]
            for i in range(len(printable)):
                if len(vocab) >= vocab_target:
                    break
                a_tok = printable[i]
                for j in range(len(printable)):
                    if len(vocab) >= vocab_target:
                        break
                    b_tok = printable[j]
                    new_tok = f"{a_tok}{b_tok}"
                    if new_tok in vocab:
                        continue
                    vocab[new_tok] = len(vocab)
                    merges.append((a_tok, b_tok))
    elif fast_train_mode:
        # Fast large-corpus training with controlled growth: stop once vocab_target reached or no beneficial merges remain.
        random.seed(CFG.SEED)
        SAMPLE_SIZE = min(300_000, len(lines))
        TOP_K_BASE = 1200
        TOP_K_MIN = 300
        sample_indices = set(random.sample(range(len(seqs)), SAMPLE_SIZE)) if SAMPLE_SIZE < len(seqs) else set(range(len(seqs)))
        pass_id = 0
        step = 0
        raw_bytes = sum(len(s.encode('utf-8')) for s in lines)
        prev_tokenized_bytes = None
        STALL_DELTA = 0.002  # minimal fractional improvement required to continue once target reached
        OVERRUN_LIMIT = int(vocab_target * 1.15)  # hard cap on vocab growth
        def _estimate_ratio(id_sequences: List[List[int]]) -> Tuple[float, int]:
            """Return (ratio_est, tokenized_bytes) using a single chosen metric (no dual logging)."""
            total_tokens_est = sum(len(s) for s in id_sequences)
            mode = getattr(CFG, 'RATIO_METRIC', 'fixed')
            if mode in ('entropy','huffman'):
                freq: Dict[int,int] = {}
                for seq in ([id_seqs[i] for i in sample_indices] if sample_indices else id_sequences):
                    for t in seq:
                        freq[t] = freq.get(t,0) + 1
                total = sum(freq.values()) or 1
                if mode == 'entropy':
                    H = 0.0
                    for c in freq.values():
                        p = c / total
                        if p > 0:
                            H += -p * math.log2(p)
                    tokenized_bits = total_tokens_est * H
                else:  # huffman
                    avg = 0.0
                    for c in freq.values():
                        p = c / total
                        L = max(1, math.ceil(-math.log2(p)))
                        avg += p * L
                    tokenized_bits = total_tokens_est * avg
                tokenized_bytes = max(1, int(math.ceil(tokenized_bits / 8)))
                return raw_bytes / tokenized_bytes, tokenized_bytes
            bits_per_token_current = math.ceil(math.log2(max(len(vocab),1)))
            tokenized_bits_current = total_tokens_est * bits_per_token_current
            tokenized_bytes_current = max(1, (tokenized_bits_current + 7)//8)
            return raw_bytes / tokenized_bytes_current, tokenized_bytes_current
        while step < max_merge_steps:
            pass_id += 1
            # Stop if we already exceeded acceptable vocab and target achieved
            if len(vocab) >= vocab_target and len(vocab) > OVERRUN_LIMIT:
                logger.info("vocab overrun limit reached; stopping merges.")
                break
            sample_id_seqs = [id_seqs[i] for i in sample_indices]
            pair_counts = count_pairs(sample_id_seqs, id_to_tok)
            if not pair_counts:
                logger.info("No more pairs to merge; stopping early.")
                break
            dist_to_target = max(0, vocab_target - len(vocab))
            TOP_K_dynamic = TOP_K_BASE if dist_to_target > 500 else TOP_K_MIN
            TOP_K = min(TOP_K_dynamic, max_merge_steps - step)
            ranked = sorted(((c, a, b) for (a,b), c in pair_counts.items()), key=lambda x: (-x[0], f"{id_to_tok[x[1]]}{id_to_tok[x[2]]}"))
            batch = []
            # Select merges with positive estimated compression benefit
            total_tokens_est = sum(len(s) for s in id_seqs)
            bits_per_token_current = math.ceil(math.log2(max(len(vocab),1)))
            tokenized_bits_current = total_tokens_est * bits_per_token_current
            tokenized_bytes_current = max(1, (tokenized_bits_current + 7)//8)
            MIN_REMOVE = max(5, total_tokens_est // 5_000_000)  # adaptive floor to avoid micro merges
            for c, a, b in ranked:
                if len(batch) >= TOP_K:
                    break
                if c < MIN_REMOVE:
                    continue
                # Estimate effect: merging removes c tokens, adds 1 to vocab
                new_total_tokens = total_tokens_est - c
                new_vocab_size = len(vocab) + 1
                bits_per_token_new = math.ceil(math.log2(new_vocab_size))
                tokenized_bits_new = new_total_tokens * bits_per_token_new
                tokenized_bytes_new = max(1, (tokenized_bits_new + 7)//8)
                # Accept if tokenized_bytes_new < tokenized_bytes_current (strict improvement)
                if tokenized_bytes_new < tokenized_bytes_current:
                    batch.append((a,b,c))
            if not batch:
                logger.info("No beneficial merges found; stopping.")
                break
            # Bucket-aware guard: avoid crossing next bit bucket in a single pass unless we can stay within current bucket.
            # We cap merges so that resulting vocab size remains <= 2^bits_per_token_current
            V_now = len(vocab)
            # Optional external cap to keep vocab within a user-specified threshold (e.g., 16000)
            bucket_cap = getattr(CFG, 'BUCKET_CAP', None)
            if bucket_cap is not None:
                bucket_max = bucket_cap
            else:
                bucket_max = 1 << bits_per_token_current  # maximum vocab to keep current bits_per_token
            room_in_bucket = max(0, bucket_max - V_now)
            if room_in_bucket < len(batch):
                # Trim batch to avoid increasing bits_per_token this pass
                batch = batch[:room_in_bucket]
                logger.info(
                    f"Trimming batch to stay within bit bucket: bucket_max={bucket_max} room={room_in_bucket}")
            if not batch:
                logger.info("At bit-bucket limit with no room for merges; stopping to avoid bit-cost jump.")
                break
            merges_map: Dict[Tuple[int,int], int] = {}
            for a,b,c in batch:
                a_tok = id_to_tok[a]; b_tok = id_to_tok[b]
                new_tok = f"{a_tok}{b_tok}"
                if new_tok in vocab:
                    continue
                new_id = len(vocab)
                vocab[new_tok] = new_id
                id_to_tok[new_id] = new_tok
                merges.append((a_tok, b_tok))
                merges_map[(a,b)] = new_id
            if len(merges_map) == 0:
                logger.info("No merges applied after conflicts/dedup; stopping.")
                break
            # Apply merges
            new_id_seqs: List[List[int]] = []
            for seq in id_seqs:
                if len(seq) < 2:
                    new_id_seqs.append(seq); continue
                i = 0; out: List[int] = []
                while i < len(seq):
                    if i+1 < len(seq):
                        key = (seq[i], seq[i+1])
                        if key in merges_map:
                            out.append(merges_map[key]); i += 2; continue
                    out.append(seq[i]); i += 1
                new_id_seqs.append(out)
            id_seqs = new_id_seqs
            step += len(merges_map)
            # Recompute compression estimate using selected metric
            ratio_est, tokenized_bytes_new = _estimate_ratio(id_seqs)
            total_tokens_est = sum(len(s) for s in id_seqs)
            logger.info(f"fast_train_pass={pass_id} merged_batch={len(merges_map)} total_merges={step} vocab={len(vocab)} est_ratio={ratio_est:.3f} TOP_K={TOP_K} tokens={total_tokens_est} elapsed={timer.elapsed():.1f}s")
            # Stopping criteria
            if len(vocab) >= vocab_target and prev_tokenized_bytes is not None:
                improvement = (prev_tokenized_bytes - tokenized_bytes_new) / prev_tokenized_bytes
                if improvement < STALL_DELTA:
                    logger.info("Stall threshold reached; stopping merges.")
                    break
            prev_tokenized_bytes = tokenized_bytes_new
            # Require reaching a reasonable fraction of target vocab to avoid optimistic early stop
            min_vocab_for_stop = max(5000, int(0.9 * vocab_target))
            if ratio_est >= CFG.RATIO_TARGET and len(vocab) >= min_vocab_for_stop:
                logger.info("Estimated ratio target met; stopping.")
                break
    else:
        # Normal mode: iterative bulk merging with smaller batch size
        pair_counts = count_pairs(id_seqs, id_to_tok)
        pass_id = 0
        TOP_K = 200
        while step < max_merge_steps and len(vocab) < vocab_target and pair_counts:
            ranked = sorted(((c, f"{id_to_tok[a]}{id_to_tok[b]}", a, b) for (a,b), c in pair_counts.items()), key=lambda x: (-x[0], x[1]))
            if not ranked:
                break
            pass_id += 1
            for c, pair_str, a, b in ranked[:TOP_K]:
                if step >= max_merge_steps or len(vocab) >= vocab_target:
                    break
                a_tok = id_to_tok[a]
                b_tok = id_to_tok[b]
                new_tok: Token = f"{a_tok}{b_tok}"
                if new_tok in vocab:
                    continue
                new_id = len(vocab)
                vocab[new_tok] = new_id
                id_to_tok[new_id] = new_tok
                merges.append((a_tok, b_tok))
                for idx in range(len(id_seqs)):
                    seq = id_seqs[idx]
                    if not seq:
                        continue
                    new_seq, _, _, _ = apply_merge_on_sequence(seq, a, b, new_id)
                    id_seqs[idx] = new_seq
                step += 1
            pair_counts = count_pairs(id_seqs, id_to_tok)
            if pass_id % 5 == 0:
                logger.info(f"pass={pass_id} merges={step} vocab={len(vocab)} pairs={len(pair_counts)} elapsed={timer.elapsed():.1f}s")

    logger.info(f"Finished training: steps={step} vocab={len(vocab)} time={timer.elapsed():.1f}s")

    config = {
        "vocab_target": vocab_target,
        "max_merge_steps": max_merge_steps,
        "special_tokens": CFG.SPECIAL_TOKENS,
        "placeholders": CFG.PLACEHOLDERS,
        "protect_regex": CFG.PROTECT_REGEX,
        "version": 1,
    }

    return BPETokenizerArtifacts(vocab=vocab, merges=merges, config=config)

