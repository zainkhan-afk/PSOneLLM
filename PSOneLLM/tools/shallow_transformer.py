"""
Python reference of the PS1 transformer in PSOneLLM, for comparing outputs.

    python3 tools/shallow_transformer.py path/to/stories260K.json
    python3 tools/shallow_transformer.py path/to/stories260K.json --vocab path/to/tok512.json

Same pipeline as src/NN/transformer.c:
    embedding -> transformer blocks (LAYERS) -> final RMSNorm -> decode (x @ embedding^T)
and the same generation as main.c: start from START_TOKEN, pick the highest-scoring token.
The PS1 uses a KV cache and this script recomputes the whole sequence every step; both give
the same result.

Uses numpy only and reads the weights from stories260K.json (tok512.json for the text, by
default next to it). Floating point throughout, so the difference to the PS1 is only its
fixed-point arithmetic. Values are printed both as real numbers and as the PS1's fixed-point
ints (x 4096) so they can be compared directly with printf output.
"""
import argparse
import json
import os

import numpy as np

# --- settings that mirror PSOneLLM/include/NN/config.h and main.c ---
DIM = 64
N_HEADS = 8
N_KV_HEADS = 4
HEAD_DIM = 8               # DIM // N_HEADS
N_REP = N_HEADS // N_KV_HEADS
FF_HIDDEN_SIZE = 172
VOCAB_SIZE = 512
MAX_SEQ_LEN = 512
NORM_EPS = 1 / 4096        # config.h NORM_EPS = 1 in 4096 = 1.0 fixed point (the trained model used 1e-5)
START_TOKEN = 0            # main.c puts token 0 at position 0 (the model was trained to start from 1, <s>)
STEPS = 100                # how many tokens to generate
LAYERS = [0, 1, 2, 3, 4]   # transformer blocks to run; [0] for the 1-layer shallow build
QUANTIZE = True            # round every weight to a multiple of 1/4096: the exact values in weights.h
PRINT_STAGES = True        # print the last position's values after each stage, for the first step

ONE = 4096                 # 1.0 in the PS1's fixed-point format


def load_weights(path, quantize=QUANTIZE):
    """All tensors from stories260K.json as float64 numpy arrays, optionally rounded like weights.h."""
    data = json.load(open(path))["weights"]
    weights = {}
    for name, t in data.items():
        a = np.array(t["data"], dtype=np.float64).reshape(t["shape"])
        weights[name] = np.round(a * ONE) / ONE if quantize else a
    return weights


def rms_norm(x, w, eps):  # x: (T, 64), w: (64,)
    # same steps as RMSNormForward: mean of squares per row, 1 / sqrt(ms + eps), times x and the weight
    ms = (x * x).mean(axis=-1, keepdims=True)  # (T, 1)
    return x / np.sqrt(ms + eps) * w  # (T, 64)


def rope_tables(max_seq_len=MAX_SEQ_LEN):
    # same formula as tables.h: angle = pos * 10000^(-2i / HEAD_DIM)
    freqs = 10000.0 ** (-np.arange(0, HEAD_DIM, 2) / HEAD_DIM)  # (4,)
    angles = np.outer(np.arange(max_seq_len), freqs)  # (512, 4)
    return np.cos(angles), np.sin(angles)


FREQS_COS, FREQS_SIN = rope_tables()


def apply_rope(x):  # x: (T, n_heads * 8), adjacent pairs (c, c + 1) rotated, like applyRoPE
    T = x.shape[0]
    i = (np.arange(0, x.shape[1], 2) % HEAD_DIM) // 2  # pair index inside its head
    cos, sin = FREQS_COS[:T, i], FREQS_SIN[:T, i]  # (T, n_pairs)
    v1, v2 = x[:, 0::2], x[:, 1::2]
    out = np.empty_like(x)
    out[:, 0::2] = v1 * cos - v2 * sin
    out[:, 1::2] = v1 * sin + v2 * cos
    return out


def attention(x, W, p):  # x: (T, 64) normalized input, p: "layers.0."
    T = x.shape[0]
    xq = x @ W[p + "attention.wq.weight"].T  # (T, 64)
    xk = x @ W[p + "attention.wk.weight"].T  # (T, 32)
    xv = x @ W[p + "attention.wv.weight"].T  # (T, 32)
    xq, xk = apply_rope(xq), apply_rope(xk)

    out = np.zeros((T, N_HEADS * HEAD_DIM))
    for h in range(N_HEADS):
        g = h // N_REP  # k/v head shared by this query head
        q = xq[:, h * HEAD_DIM:(h + 1) * HEAD_DIM]  # (T, 8)
        k = xk[:, g * HEAD_DIM:(g + 1) * HEAD_DIM]  # (T, 8)
        v = xv[:, g * HEAD_DIM:(g + 1) * HEAD_DIM]  # (T, 8)
        for r in range(T):  # causal: row r attends to positions 0..r
            scores = k[:r + 1] @ q[r] / np.sqrt(HEAD_DIM)  # (r + 1,)
            probs = np.exp(scores - scores.max())
            probs /= probs.sum()
            out[r, h * HEAD_DIM:(h + 1) * HEAD_DIM] = probs @ v[:r + 1]
    return out @ W[p + "attention.wo.weight"].T  # (T, 64)


def silu(x):
    return x / (1.0 + np.exp(-x))


def feed_forward(x, W, p):  # SwiGLU: w2(silu(w1 x) * w3 x)
    h1 = x @ W[p + "feed_forward.w1.weight"].T  # (T, 172)
    h3 = x @ W[p + "feed_forward.w3.weight"].T  # (T, 172)
    return (silu(h1) * h3) @ W[p + "feed_forward.w2.weight"].T  # (T, 64)


def transformer_block(x, W, layer, eps, stages=None):  # like transformerForward
    p = f"layers.{layer}."
    x = x + attention(rms_norm(x, W[p + "attention_norm.weight"], eps), W, p)
    if stages is not None:
        stages[f"layer {layer} after attention + residual"] = x[-1]
    x = x + feed_forward(rms_norm(x, W[p + "ffn_norm.weight"], eps), W, p)
    if stages is not None:
        stages[f"layer {layer} after feed-forward + residual"] = x[-1]
    return x


def forward(tokens, W, layers=LAYERS, eps=NORM_EPS, stages=None):
    """Logits (512,) for the last position, like forwardTransformer."""
    emb = W["tok_embeddings.weight"]  # (512, 64)
    x = emb[tokens]  # (T, 64)
    if stages is not None:
        stages["embedding"] = x[-1]
    for layer in layers:
        x = transformer_block(x, W, layer, eps, stages)
    x = rms_norm(x, W["norm.weight"], eps)
    if stages is not None:
        stages["final norm"] = x[-1]
    return x[-1] @ emb.T  # decode with the shared embedding matrix: (512,)


def load_vocab(path):
    """Token id -> text, from tok512.json (same rules as tokenToText: bytes as characters)."""
    tokens = json.load(open(path))["tokens"]
    vocab = []
    for t in tokens:
        if t["type"] in ("unknown", "control"):
            vocab.append("")
        elif t["type"] == "byte":
            b = t["id"] - 3
            vocab.append(chr(b) if b == 10 or 32 <= b < 127 else "")
        else:
            vocab.append(t["text"])
    return vocab


def token_text(vocab, prev, tok):
    s = vocab[tok]
    return s[1:] if prev == 1 and s.startswith(" ") else s


def fixed(v):  # real values -> the PS1's fixed-point ints
    return np.round(np.asarray(v) * ONE).astype(int)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Python reference of the PS1 transformer")
    parser.add_argument("model", help="stories260K.json")
    parser.add_argument("--vocab", help="tok512.json (default: next to the model)")
    args = parser.parse_args(argv)
    vocab_path = args.vocab or os.path.join(os.path.dirname(os.path.abspath(args.model)), "tok512.json")

    W = load_weights(args.model)
    vocab = load_vocab(vocab_path)
    print(f"layers {LAYERS}, weights {'rounded to 1/4096' if QUANTIZE else 'full precision'}, "
          f"eps {NORM_EPS:g}, start token {START_TOKEN}\n")

    tokens = [START_TOKEN]
    for step in range(STEPS):
        stages = {} if (PRINT_STAGES and step == 0) else None
        logits = forward(tokens, W, stages=stages)
        if stages is not None:
            print("step 0, last position, first 8 values (fixed-point ints):")
            for name, v in stages.items():
                print(f"  {name:38s} {fixed(v[:8]).tolist()}")
            print(f"  {'logits':38s} {fixed(logits[:8]).tolist()}\n")

        nxt = int(np.argmax(logits))  # like greedySelection: highest score, first one on ties
        print(f"step {step:2d}  seqLen {len(tokens):3d}  next token {nxt:3d}  score {logits[nxt]:+.4f} "
              f"({int(fixed(logits[nxt])):6d})  {token_text(vocab, tokens[-1], nxt)!r}")
        tokens.append(nxt)
        if len(tokens) >= MAX_SEQ_LEN:
            break

    text = "".join(token_text(vocab, tokens[i - 1], tokens[i]) for i in range(1, len(tokens)))
    print(f"\ntokens: {tokens}\ntext:   {text!r}")


if __name__ == "__main__":
    main()
