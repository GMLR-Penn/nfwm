"""Skip unused stored video frames without changing actions or sample indices."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch


def load_slice(self, ep_idx, start, end):
    self._open()
    first, last = self.offsets[ep_idx] + start, self.offsets[ep_idx] + end
    steps = {}
    for col in self._keys:
        cached = col in self._cache
        source = self._cache[col] if cached else self.h5_file[col]
        # Compressed chunks can make strided HDF5 selections more expensive.
        # Keep their existing contiguous read/decompression path unchanged.
        direct = (
            not cached
            and col.startswith("pixels")
            and source.ndim == 4
            and source.chunks is None
            and not source.is_virtual
            and self.frameskip > 1
        )
        if direct:
            data = source[first : last : self.frameskip]
        else:
            data = source[first:last]
            if col != "action":
                data = data[:: self.frameskip]
        if data.dtype == np.object_ or data.dtype.kind in ("S", "U"):
            value = data[0] if len(data) else b""
            steps[col] = value.decode() if isinstance(value, bytes) else value
        else:
            steps[col] = torch.from_numpy(data)
            if data.ndim == 4 and data.shape[-1] in (1, 3):
                steps[col] = steps[col].permute(0, 3, 1, 2)
    return self.transform(steps) if self.transform else steps


@contextmanager
def strided_hdf5_reads(dataset_class):
    with patch.object(dataset_class, "_load_slice", load_slice):
        yield
