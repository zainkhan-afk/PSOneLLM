# PSOneLLM

A 260K-parameter LLaMA-style language model running on the original Sony PlayStation (1994): a 33.9 MHz MIPS R3000A with 2 MB of RAM and no floating-point unit. All maths is done in integer fixed point.

![PSOneLLM generating a story in DuckStation](docs/demo.gif)

*Real-time capture from DuckStation, Release build: the first minute of generation from token 0.*

The model is `stories260K` from [llama2.c](https://github.com/karpathy/llama2.c), trained on the [TinyStories](https://arxiv.org/abs/2305.07759) dataset, so it writes short children's stories. Starting from token 0, the PS1 generates:

> s.
> One day, a little girl named Lily came to the park. She saw a big tree and wanted to play with it. She asked her mom, "Mom, can I have a cap?" Her mom said, "Yes, it's time to go to the park."
> Lily was very excited to go to the p…

## Numbers

| | |
|---|---|
| Parameters | 260,032 (5 layers, dim 64) |
| RAM used | ~1.7 MB of 2 MB |
| Speed | ~0.24 s per token at the start, ~0.6 s by token 150 (Release build, measured in DuckStation) |
| Output | identical, token for token, to a NumPy reference using the same rounded weights (first 100 tokens checked) |

Memory breakdown:

| Part | Size |
|---|---|
| Weights (`include/NN/weights.h`) | 1,016 KB |
| KV cache (5 layers × K and V, 512 × 32 each) | 640 KB |
| Other buffers (one token at a time) | 8 KB |
| Code and other static data | ~57 KB |

## The model

| | |
|---|---|
| Layers | 5 |
| Model dimension | 64 |
| Attention heads | 8 query heads, 4 key/value heads (grouped-query attention), head size 8 |
| Feed-forward | SwiGLU, hidden size 172 |
| Positions | RoPE, context of 512 tokens |
| Normalisation | RMSNorm |
| Vocabulary | 512 tokens; the output layer shares the embedding matrix |

## How it works

- **Fixed point.** Every value is a 32-bit `int` with 12 fractional bits (1.0 = 4096). Products are summed in 64 bits and shifted back by 12; divisions are `(a << 12) / b`. The weights are rounded to this format once, offline.
- **Maths functions.** `exp` uses a 33-entry table of 2^(-k/32) with linear interpolation; it is used by softmax and SiLU. Square roots (for RMSNorm) use PSn00bSDK's `SquareRoot12`, which runs partly on the GTE coprocessor. RoPE's sines and cosines are a precomputed table.
- **Layers.** Each layer is a struct that starts with a `BaseLayer` holding `forward` and `destroy` function pointers, so layers can be chained in a `Network` like objects in a class hierarchy. Shared scratch buffers live in a `ForwardCtx`.
- **KV cache.** Each step runs only the newest token through the model. Its key and value are written into a per-layer cache, and its query attends to all cached positions. Every other buffer holds a single row. Without the cache, the same model needed about 3.3 MB and did not fit.
- **Decoding.** The next token is the highest-scoring one (greedy). Token text comes from a 512-entry table in `include/primitives/tables.h`; the few non-ASCII tokens are mapped to ASCII.

Differences from the original model: fixed-point rounding, and an RMSNorm epsilon of 1/4096 (the smallest fixed-point step) instead of 1e-5.

## Building

Requirements:

- [PSn00bSDK](https://github.com/Lameguy64/PSn00bSDK), installed at `~/psn00bsdk` (tested with 0.24)
- CMake 3.21 or newer
- Ninja

```bash
cd PSOneLLM
make
```

| Command        | What it does                                |
|----------------|---------------------------------------------|
| `make`         | Configures on first run, then builds        |
| `make clean`   | Deletes `build/` and `image/`               |
| `make rebuild` | `clean` + `make`                            |

If the SDK is installed somewhere else:

```bash
make PSN00BSDK_PREFIX=/path/to/psn00bsdk
```

Output:

- `PSOneLLM/image/psonellm.bin` / `psonellm.cue`: CD image
- `PSOneLLM/build/psonellm.exe`: PS-EXE, can be loaded directly in an emulator

The build type is set in `CMakePresets.json`. Release (`-O3`) is about 3.4× faster than Debug (`-Og`) but removes all `assert` checks, so use Debug while changing code.

## Running

Open `PSOneLLM/image/psonellm.cue` (or `PSOneLLM/build/psonellm.exe`) in an emulator such as [DuckStation](https://github.com/stenzek/duckstation). The story appears on screen one token at a time. `printf` output goes to the PS1's TTY, which DuckStation shows when TTY logging is enabled in its advanced settings.

## Tools

All three scripts need Python 3 and NumPy only (no PyTorch or SentencePiece). Start with `stories260K.pt` and `tok512.model` from [karpathy/tinyllamas](https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K).

- `tools/convert_to_json.py` converts them to `stories260K.json` and `tok512.json`, which the other two scripts read. It reads the checkpoint's zip/pickle format and the tokenizer's protobuf format directly:

  ```bash
  python3 PSOneLLM/tools/convert_to_json.py path/to/stories260K.pt path/to/tok512.model
  ```

- `tools/export_weights.py` regenerates `include/NN/weights.h`, rounding every weight to fixed point and checking every tensor's shape:

  ```bash
  python3 PSOneLLM/tools/export_weights.py path/to/stories260K.json
  ```

- `tools/shallow_transformer.py` is a NumPy reference of the same pipeline (floating point, with the weights rounded exactly like `weights.h`). It prints each generated token, so the PS1's output can be compared with it token for token:

  ```bash
  python3 PSOneLLM/tools/shallow_transformer.py path/to/stories260K.json
  ```

## Project layout

```
PSOneLLM/
├── main.c                  generation loop and on-screen text
├── include/                headers, included relative to this folder, e.g. "NN/config.h"
│   ├── NN/config.h         model sizes and fixed-point settings
│   ├── NN/weights.h        generated weights
│   └── primitives/tables.h RoPE tables, exp table, vocabulary
├── src/
│   ├── NN/Stories260k.c    builds the model and runs one token through it
│   ├── NN/network.c        layer constructors and the layer chain
│   ├── NN/layers/          embedding, RMSNorm, attention, feed-forward, linear, transformer block
│   ├── primitives/         matrix maths, fixed-point exp, activations
│   └── graphics/           display and font setup
└── tools/                  weight export and the Python reference
```

Source files anywhere under `src/` are picked up automatically on the next `make`.

## Credits

- Model and tokenizer: `stories260K` and `tok512` from [llama2.c](https://github.com/karpathy/llama2.c) by Andrej Karpathy (MIT License). `include/NN/weights.h` and the vocabulary table in `include/primitives/tables.h` are derived from them.
- Training data: [TinyStories](https://arxiv.org/abs/2305.07759) by Ronen Eldan and Yuanzhi Li.
- [PSn00bSDK](https://github.com/Lameguy64/PSn00bSDK) (MPL 2.0) for the PlayStation libraries and toolchain setup.

## License

This project is under the MIT License: see [LICENSE](LICENSE).

`include/NN/weights.h` and the vocabulary table in `include/primitives/tables.h` are derived from llama2.c's `stories260K` model and `tok512` tokenizer, which are under the MIT License: see [LICENSE-llama2.c](LICENSE-llama2.c). The model weights are also listed as MIT on [karpathy/tinyllamas](https://huggingface.co/karpathy/tinyllamas).
