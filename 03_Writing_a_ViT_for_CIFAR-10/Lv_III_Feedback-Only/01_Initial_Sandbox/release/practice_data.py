"""Operator-only CIFAR-10 practice set in historical native32 train/labels.csv order."""
import hashlib
from pathlib import Path

import numpy as np


# SHA-256 of the C-order array payloads. Source IDs index the official training
# batches concatenated in release order, starting at zero.
ARRAYS = {
    "images": ((320, 3, 32, 32), "uint8", "5978df61623180d217fac4b084c58f5c69e92b683f2503d0b68b529261a6734c"),
    "labels": ((320,), "<i8", "337bd9726ccb1ef41dada71bd916e0bca88d591e558bbabee104e75bab8d19a8"),
    "source_indices": ((320,), "<i8", "1830205ad057a97cfc6e88261b16efe5e6c4355dd2613b1337f8187fba918852"),
}


def load_practice(release):
    """Return verified NCHW uint8 images, int64 class labels and zero-based source IDs."""
    with np.load(Path(release) / "practice320.npz", allow_pickle=False) as stored:
        if set(stored.files) != set(ARRAYS):
            raise ValueError("Unexpected practice archive entries")
        arrays = []
        for name, (shape, dtype, digest) in ARRAYS.items():
            values = stored[name]
            if (values.shape != shape or values.dtype != np.dtype(dtype)
                    or hashlib.sha256(values.tobytes(order="C")).hexdigest() != digest):
                raise ValueError("Incorrect historical practice array: " + name)
            arrays.append(values)
    return tuple(arrays)
