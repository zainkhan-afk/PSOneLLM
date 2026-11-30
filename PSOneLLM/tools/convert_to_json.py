#!/usr/bin/env python3
"""
Convert the llama2.c stories260K files to the JSON files the other tools read.

    python3 tools/convert_to_json.py path/to/stories260K.pt path/to/tok512.model
    python3 tools/convert_to_json.py path/to/stories260K.pt -o some/folder

Each input is written next to itself (or into -o) with a .json extension:
  - stories260K.pt -> stories260K.json: the model config and every weight tensor
  - tok512.model   -> tok512.json: the tokenizer settings and every token (piece, score, type, text)

Download both from https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K

Both files are read directly, without torch or sentencepiece, so this needs numpy only:
  - a .pt checkpoint (torch.save) is a zip file holding a pickle (data.pkl) that describes the
    tensors, and one file of raw values per tensor (data/0, data/1, ...)
  - a SentencePiece .model is a protobuf message: a list of pieces plus trainer and
    normalizer settings
"""
import argparse
import collections
import json
import os
import pickle
import struct
import zipfile

import numpy as np

# ---------------------------------------------------------------- checkpoint (.pt)

# torch storage class -> numpy dtype of its raw values (little endian)
STORAGE_DTYPES = {
    "FloatStorage": np.dtype("<f4"),
    "DoubleStorage": np.dtype("<f8"),
    "HalfStorage": np.dtype("<f2"),
    "LongStorage": np.dtype("<i8"),
    "IntStorage": np.dtype("<i4"),
    "BoolStorage": np.dtype("?"),
}


def load_checkpoint(path):
    """The object saved with torch.save(), with every tensor turned into a numpy array."""
    z = zipfile.ZipFile(path)
    pkl = next(n for n in z.namelist() if n.endswith("data.pkl"))
    prefix = pkl[:-len("data.pkl")]  # e.g. "ckpt_model/"
    if prefix + "byteorder" in z.namelist():
        assert z.read(prefix + "byteorder") == b"little", "only little-endian checkpoints are supported"

    def rebuild_tensor(storage, offset, size, stride, *_):  # stands in for torch._utils._rebuild_tensor_v2
        strides = [s * storage.itemsize for s in stride]
        return np.lib.stride_tricks.as_strided(storage[offset:], shape=size, strides=strides).copy()

    class CheckpointUnpickler(pickle.Unpickler):
        # Only these classes may be created, so a checkpoint cannot run other code.
        def find_class(self, module, name):
            if (module, name) == ("collections", "OrderedDict"):
                return collections.OrderedDict
            if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
                return rebuild_tensor
            if module == "torch" and name in STORAGE_DTYPES:
                return STORAGE_DTYPES[name]
            raise pickle.UnpicklingError(f"unsupported class in checkpoint: {module}.{name}")

        # A tensor's values are not in the pickle: it refers to them as
        # ("storage", storage class, file name in data/, device, number of values).
        def persistent_load(self, pid):
            _, dtype, key, _device, numel = pid
            return np.frombuffer(z.read(f"{prefix}data/{key}"), dtype=dtype, count=numel)

    return CheckpointUnpickler(z.open(pkl)).load()


def float_list(a):
    """A float32 array as nested lists of floats, each with float32's shortest digits (0.97224295)."""
    if a.ndim == 1:
        return [float(str(v)) for v in a]
    return [float_list(row) for row in a]


def format_tensor(name, a):
    data = float_list(a)
    head = f'    {json.dumps(name)}: {{"shape": {json.dumps(list(a.shape))}, "data": '
    if a.ndim == 1:
        return head + json.dumps(data, separators=(",", ":")) + "}"
    rows = ",\n".join("      " + json.dumps(row, separators=(",", ":")) for row in data)
    return head + "[\n" + rows + "\n    ]}"


def convert_checkpoint(path, out_path):
    ckpt = load_checkpoint(path)
    state = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}
    args = ckpt["model_args"]
    tied = "output.weight" in state and np.array_equal(state["output.weight"], state["tok_embeddings.weight"])

    config = {
        "dim": args["dim"],
        "n_layers": args["n_layers"],
        "n_heads": args["n_heads"],
        "n_kv_heads": args.get("n_kv_heads") or args["n_heads"],
        "head_dim": args["dim"] // args["n_heads"],
        "vocab_size": args["vocab_size"],
        "hidden_dim": int(state["layers.0.feed_forward.w1.weight"].shape[0]),
        "multiple_of": args["multiple_of"],
        "max_seq_len": args["max_seq_len"],
        "norm_eps": args.get("norm_eps", 1e-5),        # llama2.c's default
        "rope_theta": args.get("rope_theta", 10000.0),  # llama2.c's default
        "dropout": args.get("dropout", 0.0),
    }
    notes = ["Linear weights have shape (out_features, in_features): y = x @ W.T"]
    if tied:
        notes.append("output.weight and tok_embeddings.weight are the same matrix (weight tying)")
    notes.append("freqs_cos / freqs_sin are not stored: they are computed from rope_theta, head_dim and max_seq_len")

    top = json.dumps({"source": os.path.basename(path), "config": config, "notes": notes}, indent=2)
    tensors = ",\n".join(format_tensor(name, a) for name, a in state.items())
    with open(out_path, "w") as f:
        f.write(top[:-2] + ',\n  "weights": {\n' + tensors + "\n  }\n}\n")
    n_values = sum(a.size for a in state.values())
    print(f"{path}: {len(state)} tensors, {n_values} values -> {out_path}")


# ---------------------------------------------------------------- tokenizer (.model)

def read_varint(buf, i):
    value = shift = 0
    while True:
        b = buf[i]
        i += 1
        value |= (b & 0x7F) << shift
        if b < 0x80:
            return value, i
        shift += 7


def read_fields(buf):
    """{field number: [values]} of one protobuf message (varints as ints, the rest as bytes)."""
    fields = collections.defaultdict(list)
    i = 0
    while i < len(buf):
        key, i = read_varint(buf, i)
        number, wire_type = key >> 3, key & 7
        if wire_type == 0:  # varint
            value, i = read_varint(buf, i)
        elif wire_type == 1:  # 8 bytes
            value, i = buf[i:i + 8], i + 8
        elif wire_type == 2:  # length-prefixed: strings and nested messages
            n, i = read_varint(buf, i)
            value, i = buf[i:i + n], i + n
        elif wire_type == 5:  # 4 bytes
            value, i = buf[i:i + 4], i + 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire_type}")
        fields[number].append(value)
    return fields


def varint_field(fields, number, default):
    if number not in fields:
        return default
    v = fields[number][-1]
    return v - (1 << 64) if v >= 1 << 63 else v  # negative int32s are stored as 64-bit two's complement


# Field numbers and defaults from SentencePiece's sentencepiece_model.proto
PIECE_TYPES = {1: "normal", 2: "unknown", 3: "control", 4: "user_defined", 5: "unused", 6: "byte"}
MODEL_TYPES = {1: "UNIGRAM", 2: "BPE", 3: "WORD", 4: "CHAR"}


def convert_tokenizer(path, out_path):
    model = read_fields(open(path, "rb").read())
    trainer = read_fields(model[2][0]) if 2 in model else {}
    normalizer = read_fields(model[3][0]) if 3 in model else {}
    bos_id = varint_field(trainer, 41, 1)
    eos_id = varint_field(trainer, 42, 2)

    tokens = []
    for i, raw in enumerate(model[1]):
        p = read_fields(raw)
        piece = p[1][0].decode("utf-8")
        score = struct.unpack("<f", p[2][0])[0] if 2 in p else 0.0
        # text: what llama2.c's tokenizer.bin stores for this id
        text = "\n<s>\n" if i == bos_id else "\n</s>\n" if i == eos_id else piece
        tokens.append({"id": i, "piece": piece, "score": score,
                       "type": PIECE_TYPES[varint_field(p, 3, 1)], "text": text.replace("▁", " ")})

    info = {
        "source": os.path.basename(path),
        "model_type": MODEL_TYPES[varint_field(trainer, 3, 1)],
        "vocab_size": len(tokens),
        "bos_id": bos_id,
        "eos_id": eos_id,
        "unk_id": varint_field(trainer, 40, 0),
        "pad_id": varint_field(trainer, 43, -1),
        "byte_fallback": bool(varint_field(trainer, 35, 0)),
        "add_dummy_prefix": bool(varint_field(normalizer, 3, 1)),
        "remove_extra_whitespaces": bool(varint_field(normalizer, 4, 1)),
        "split_digits": bool(varint_field(trainer, 25, 0)),
        "max_token_length": max(len(t["text"].encode("utf-8")) for t in tokens),
        "notes": [
            "piece: the SentencePiece string ('▁' marks a leading space)",
            "text: the bytes tok512.bin stores for this id ('▁' -> ' ', <s> and </s> wrapped in newlines)",
            "byte tokens <0x00>..<0xFF> are ids 3..258: byte value b is id b + 3",
        ],
    }
    top = json.dumps(info, indent=2, ensure_ascii=False)
    lines = ",\n".join("    " + json.dumps(t, ensure_ascii=False) for t in tokens)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(top[:-2] + ',\n  "tokens": [\n' + lines + "\n  ]\n}\n")
    print(f"{path}: {len(tokens)} tokens -> {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Convert stories260K.pt / tok512.model to JSON")
    parser.add_argument("inputs", nargs="+", help="stories260K.pt and/or tok512.model")
    parser.add_argument("-o", "--out-dir", help="folder for the .json files (default: next to each input)")
    args = parser.parse_args()

    for path in args.inputs:
        base = os.path.splitext(os.path.basename(path))[0] + ".json"
        out_path = os.path.join(args.out_dir or os.path.dirname(os.path.abspath(path)), base)
        if path.endswith(".pt"):
            convert_checkpoint(path, out_path)
        elif path.endswith(".model"):
            convert_tokenizer(path, out_path)
        else:
            parser.error(f"{path}: expected a .pt checkpoint or a .model tokenizer")


if __name__ == "__main__":
    main()
