"""TFRecord files of tf.train.Example records, read without TensorFlow.

Record framing: uint64 length, uint32 masked CRC of the length, payload, uint32 masked CRC of the payload
(little endian; the CRCs are not checked). Example protobuf: Features{map<string, Feature>}, where a Feature is
one of BytesList (1), FloatList (2) or Int64List (3).
"""

import gzip
import struct

import numpy as np


def read_records(path: str):
    """Payloads of the records of a .tfrecord or .tfrecord.gz file."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as f:
        data = f.read()
    pos, out = 0, []
    while pos < len(data):
        (n,) = struct.unpack_from("<Q", data, pos)
        pos += 12
        out.append(data[pos:pos + n])
        pos += n + 4
    if pos != len(data):
        raise ValueError(f"{path}: truncated record")
    return out


def _varint(buf, pos: int):
    result = shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, pos
        shift += 7


def _fields(buf):
    pos = 0
    while pos < len(buf):
        key, pos = _varint(buf, pos)
        num, wire = key >> 3, key & 7
        if wire == 0:
            value, pos = _varint(buf, pos)
        elif wire == 2:
            n, pos = _varint(buf, pos)
            value, pos = buf[pos:pos + n], pos + n
        elif wire == 5:
            value, pos = buf[pos:pos + 4], pos + 4
        elif wire == 1:
            value, pos = buf[pos:pos + 8], pos + 8
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
        yield num, wire, value


def _int64(v: int) -> int:
    return v - (1 << 64) if v >= 1 << 63 else v


def _feature(buf):
    for kind, _, inner in _fields(buf):
        if kind == 1:
            return [bytes(v) for _, _, v in _fields(inner)]
        if kind == 2:
            vals = [np.frombuffer(v, "<f4") for _, _, v in _fields(inner)]  # packed or one value per field
            return np.concatenate(vals) if vals else np.zeros(0, np.float32)
        if kind == 3:
            vals = []
            for _, wire, v in _fields(inner):
                if wire == 2:
                    p = 0
                    while p < len(v):
                        x, p = _varint(v, p)
                        vals.append(_int64(x))
                else:
                    vals.append(_int64(v))
            return np.asarray(vals, dtype=np.int64)
    return None


def parse_example(payload: bytes) -> dict:
    """name -> list[bytes] (BytesList), float32 array (FloatList) or int64 array (Int64List)."""
    buf = memoryview(payload)
    out = {}
    for num, _, features in _fields(buf):
        if num != 1:
            continue
        for fnum, _, entry in _fields(features):
            if fnum != 1:
                continue
            key, value = None, None
            for enum, _, v in _fields(entry):
                if enum == 1:
                    key = bytes(v).decode()
                elif enum == 2:
                    value = _feature(v)
            out[key] = value
    return out
