"""Build a lossless reference GGUF from the official MXFP4 transport checkpoint.

Following danil-van's baseline, use devteapot's ds4 Mistral 5 implementation:
https://github.com/devteapot/ds4/tree/0454c459cdbdb96d93840a2940fce86502085d61
The pinned ds4 converter expects individual floating-point expert matrices.
Adapt its input to the actual packed U8 tensors, without touching ds4 inference.
"""
import argparse
from pathlib import Path
import subprocess
import sys
import numpy as np

REV = "0454c459cdbdb96d93840a2940fce86502085d61"


def ggml_blocks(raw, scales):
    """Move the scale in front, pairing code j with code j+16 inside each 32-value block."""
    w = np.frombuffer(raw, np.uint8).reshape(-1, 16)
    out = np.empty((len(w), 17), np.uint8)
    out[:, 0] = np.frombuffer(scales, np.uint8)
    a, b = w[:, :8], w[:, 8:]
    out[:, 1::2] = (a & 15) | (b << 4)
    out[:, 2::2] = (a >> 4) | (b & 240)
    return out.tobytes()


def check_layout():
    rng = np.random.default_rng(905)
    raw = rng.integers(0, 256, (4096, 16), dtype=np.uint8)
    scales = rng.integers(0, 255, 4096, dtype=np.uint8)
    encoded = np.frombuffer(ggml_blocks(raw, scales), np.uint8).reshape(-1, 17)
    assert np.array_equal(encoded[:, 0], scales)
    original = np.stack((raw & 15, raw >> 4), axis=2).reshape(-1, 32)
    restored = np.concatenate((encoded[:, 1:] & 15, encoded[:, 1:] >> 4), axis=1)
    assert np.array_equal(original, restored)


def build(ds4, checkpoint, out):
    if out.exists():
        raise FileExistsError(out)
    rev = subprocess.check_output(["git", "-C", str(ds4), "rev-parse", "HEAD"], text=True).strip()
    if rev != REV:
        raise ValueError(f"Expected ds4 at {REV}, got {rev}")
    sys.path.insert(0, str(ds4 / "gguf-tools"))
    import mistral5_convert as c

    class Transport(c.SafetensorsStore):
        def info(self, key):
            info = super().info(key)
            if info["dtype"] == "U8" and ".experts." in key and key.endswith(".weight"):
                rows, packed = info["shape"]
                return {**info, "shape": [rows, 2*packed]}
            return info

        def read_raw(self, key):
            raw, kind, shape = super().read_raw(key)
            if kind != "U8":
                return raw, kind, shape
            rows, packed = shape
            scales, st, dims = super().read_raw(key+"_scale")
            if st != "U8" or dims != [rows, packed//16] or packed % 16:
                raise ValueError(f"unexpected MXFP4 geometry for {key}")
            return ggml_blocks(raw, scales), "PACKED", [rows, 2*packed]

    class Lossless(c.QuantsLib):
        def encode_raw_mt(self, raw, src_dtype, shape, qtype, n_threads=1):
            if (src_dtype, qtype) in {("BF16",c.QTYPE_BF16), ("F32",c.QTYPE_F32), ("PACKED",c.QTYPE_MXFP4)}:
                return raw
            if (src_dtype, qtype) == ("BF16", c.QTYPE_F32):
                return (np.frombuffer(raw, "<u2").astype("<u4") << 16).tobytes()
            raise ValueError(f"unexpected conversion {src_dtype} to {qtype}")

    c.SafetensorsStore, c.QuantsLib = Transport, Lossless
    c.convert_checkpoint(str(checkpoint), str(out), c.QTYPE_BF16, c.QTYPE_MXFP4, None)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--ds4", type=Path, required=True)
    args.add_argument("--checkpoint", type=Path, required=True)
    args.add_argument("--out", type=Path, required=True)
    check_layout()
    build(**vars(args.parse_args()))
