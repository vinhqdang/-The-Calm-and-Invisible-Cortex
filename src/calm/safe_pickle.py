"""Restricted loader for WESAD ``.pkl`` files.

Plain ``pickle.load`` executes arbitrary callables embedded in a file. This
module only resolves the handful of numpy/builtin globals needed to rebuild
the arrays stored in the WESAD pickles and rejects everything else.
"""

import pickle

ALLOWED_GLOBALS = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("builtins", "dict"),
    ("builtins", "list"),
    ("_codecs", "encode"),
}


class SafeU(pickle.Unpickler):
    """Unpickler that refuses every global outside ``ALLOWED_GLOBALS``."""

    def find_class(self, module, name):
        if (module, name) in ALLOWED_GLOBALS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def load(path):
    """Load a WESAD pickle with the restricted unpickler."""
    with open(path, "rb") as fh:
        return SafeU(fh, encoding="latin1").load()


# --- pandas Series pickles (UNIVERSE dataset) -------------------------------
# The labelled UNIVERSE segments are pickled pandas Series. They are read without
# constructing any pandas object: every allowed global is mapped to a local stand-in
# that only records its arguments, and all other globals are refused.

class _Record:
    """Stand-in for Series and SingleBlockManager: keeps the pickled state."""

    def __init__(self, *args, **kwargs):
        self.args = args
        self.state = None

    def __setstate__(self, state):
        self.state = state


def _frombuffer(buf, dtype, shape, order):
    import numpy as np
    return np.frombuffer(buf, dtype=dtype).reshape(shape, order=order).copy()


def _new_index(cls, d):
    return ("index", d)


def _series_globals():
    import numpy as np
    return {
        ("builtins", "slice"): slice,
        ("numpy", "dtype"): np.dtype,
        ("numpy.core.numeric", "_frombuffer"): _frombuffer,
        ("numpy._core.numeric", "_frombuffer"): _frombuffer,
        ("pandas.core.indexes.base", "_new_Index"): _new_index,
        ("pandas.core.indexes.numeric", "Int64Index"): "Int64Index",
        ("pandas.core.indexes.base", "Index"): "Index",
        ("pandas.core.internals.managers", "SingleBlockManager"): _Record,
        ("pandas.core.series", "Series"): _Record,
    }


class _SeriesU(pickle.Unpickler):
    def find_class(self, module, name):
        table = _series_globals()
        if (module, name) in table:
            return table[(module, name)]
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def load_series(path):
    """(index, values) of a pickled pandas Series, read with stand-ins only."""
    import numpy as np
    with open(path, "rb") as fh:
        obj = _SeriesU(fh).load()
    if not isinstance(obj, _Record) or not isinstance(obj.state, dict) or "_mgr" not in obj.state:
        raise pickle.UnpicklingError(f"{path}: not a pickled Series")
    mgr = obj.state["_mgr"]
    st = mgr.state
    if isinstance(st, tuple) and len(st) == 4 and isinstance(st[3], dict):
        inner = next(iter(st[3].values()))
        index = inner["axes"][0]
        values = inner["blocks"][0]["values"]
    else:
        raise pickle.UnpicklingError(f"{path}: unexpected Series layout")
    if isinstance(index, tuple) and index[0] == "index":
        index = index[1]["data"]
    return np.asarray(index), np.asarray(values, dtype=float).ravel()
