"""Convert Borzoi TFRecord shards → WebDataset .tar shards.

Usage:
    python src/training/tfrecord_to_webdataset.py \
        --input data/borzoi_corpus \
        --output data/webdataset_shards \
        --shard_size 2GB
"""

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path

import numpy as np
import webdataset as wds

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(message)s")

NUCLEOTIDES = b"ACGT"
SEQ_LEN = 524_288


def parse_size(s: str) -> int:
    s = s.upper()
    if s.endswith("GB"):
        return int(float(s[:-2]) * 1_000_000_000)
    if s.endswith("MB"):
        return int(float(s[:-2]) * 1_000_000)
    return int(s)


def decode_tfrecord_sequence(raw_bytes: bytes) -> tuple[str, np.ndarray]:
    """Minimal TFRecord reader — decode Borzoi record format."""
    try:
        import tensorflow as tf
        example = tf.train.Example()
        example.ParseFromString(raw_bytes)
        feat = example.features.feature
        seq_enc = np.frombuffer(feat["sequence"].bytes_list.value[0], dtype=np.int8)
        targets = np.frombuffer(feat["target"].bytes_list.value[0], dtype=np.float16)
        seq_str = "".join(NUCLEOTIDES[i].decode() for i in seq_enc)
        return seq_str, targets
    except ImportError:
        raise RuntimeError(
            "TensorFlow not installed. Install with: pip install tensorflow-cpu"
        )


def convert_split(input_dir: Path, output_dir: Path, split: str, shard_bytes: int):
    output_dir.mkdir(parents=True, exist_ok=True)
    tfr_files = sorted((input_dir / split).glob("*.tfr"))
    if not tfr_files:
        tfr_files = sorted(input_dir.glob(f"*{split}*.tfr"))

    if not tfr_files:
        log.warning(f"No TFRecord files found for split '{split}' in {input_dir}")
        return

    pattern = str(output_dir / f"{split}-%06d.tar")
    n_written = 0

    with wds.ShardWriter(pattern, maxsize=shard_bytes) as sink:
        for tfr_path in tfr_files:
            log.info(f"Converting {tfr_path.name} ...")
            try:
                import tensorflow as tf
                ds = tf.data.TFRecordDataset(str(tfr_path), compression_type="ZLIB")
                for raw in ds.as_numpy_iterator():
                    seq_str, targets = decode_tfrecord_sequence(raw)
                    sample = {
                        "__key__": f"{split}/{n_written:08d}",
                        "seq.txt": seq_str.encode(),
                        "targets.npy": targets.astype(np.float32).tobytes(),
                    }
                    sink.write(sample)
                    n_written += 1
            except Exception as e:
                log.error(f"Error converting {tfr_path}: {e}")
                raise

    log.info(f"Wrote {n_written} samples for split '{split}'")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--shard_size", default="2GB")
    parser.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    args = parser.parse_args()

    shard_bytes = parse_size(args.shard_size)
    for split in args.splits:
        convert_split(args.input, args.output, split, shard_bytes)

    log.info("Conversion complete.")


if __name__ == "__main__":
    main()
