"""CheXmask run-length decoding and the patient split check."""
import numpy as np


def rle_decode(rle: str, shape) -> np.ndarray:
    """CheXmask RLE: space-separated (start, length) pairs, row-major. See tests for the convention check."""
    s = np.array(str(rle).split(), dtype=np.int64)
    out = np.zeros(shape[0] * shape[1], np.uint8)
    for a, n in zip(s[0::2] , s[1::2]):
        out[a:a + n] = 1
    return out.reshape(shape)


def assert_patient_disjoint(df) -> None:
    n = df.groupby("patient").split.nunique()
    if (n > 1).any():
        raise ValueError(f"patient leakage: {list(n[n > 1].index[:5])}")
