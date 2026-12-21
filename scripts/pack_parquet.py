"""Bounded multi-file Parquet to little-endian int32 stream, one row at a time."""
import argparse
import json
import os
import sys
import tempfile
from array import array
from pathlib import Path

from adhara_core import BOS_ID, EOS_ID, ByteBPETokenizer


def pack_files(paths, tokenizer, destination, *, shard_tokens=16_777_216, column="text", batch_rows=64, dtype="int32"):
    import pyarrow.parquet as pq

    dtype = str(dtype).lower()
    if dtype not in ("int32", "uint16"):
        raise ValueError(f"unsupported dtype={dtype!r}; expected 'int32' or 'uint16'")
    arr_code = "H" if dtype == "uint16" else "i"
    item_bytes = 2 if dtype == "uint16" else 4
    ext = ".u16.bin" if dtype == "uint16" else ".bin"
    if dtype == "uint16" and tokenizer.vocab_size > 65536:
        raise ValueError("uint16 shards require vocab_size <= 65536")

    if min(shard_tokens, batch_rows) < 1 or destination.exists():
        raise ValueError("choose positive sizes and a new output directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "packed"
        staged.mkdir()
        sizes = []
        handle = None
        try:
            for path in paths:
                reader = pq.ParquetFile(path)
                for batch in reader.iter_batches(batch_size=batch_rows, columns=[column], use_threads=False):
                    for scalar in batch.column(0):
                        text = scalar.as_py()
                        if text is None or not text.strip():
                            continue
                        tokens = array(arr_code, [BOS_ID, *tokenizer.encode(text, allow_special=False), EOS_ID])
                        if tokens.itemsize != item_bytes:
                            raise ValueError(f"expected {item_bytes * 8}-bit integers")
                        if sys.byteorder != "little":
                            tokens.byteswap()
                        start = 0
                        while start < len(tokens):
                            if not sizes or sizes[-1] == shard_tokens:
                                if handle:
                                    handle.close()
                                handle = (staged / f"{len(sizes):08d}{ext}").open("wb")
                                sizes.append(0)
                            n = min(len(tokens)-start, shard_tokens-sizes[-1])
                            tokens[start:start+n].tofile(handle)
                            start += n
                            sizes[-1] += n
                reader.close()
        finally:
            if handle:
                handle.close()
        if not sizes:
            raise ValueError("empty corpus")
        tokenizer.save(staged / "tokenizer.json")
        (staged / "sizes.json").write_text(json.dumps(sizes))
        os.replace(staged, destination)
    return sizes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="+")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--column", default="text")
    parser.add_argument("--shard-tokens", type=int, default=16_777_216)
    parser.add_argument("--dtype", choices=("int32", "uint16"), default="int32")
    args = parser.parse_args()
    print(pack_files(args.source, ByteBPETokenizer.load(args.tokenizer), args.out,
                     shard_tokens=args.shard_tokens, column=args.column, dtype=args.dtype))
