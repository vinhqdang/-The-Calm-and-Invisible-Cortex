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
