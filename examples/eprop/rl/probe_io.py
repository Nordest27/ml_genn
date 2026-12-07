"""Reads a probe file written by monitors.ProbeRecorder. Windowed probes (probe.every) keep each completed window in
its own file <stem>_w<k>.npz next to the main <stem>.npz (since 2026-12-06; older runs have every window inside the
main file). load(path) returns a read-only mapping with the same keys either way: P["w3_counts"], P["window_starts"]..."""
import os

import numpy as np


class Probe:
    def __init__(self, path):
        self.path, self.main = path, np.load(path)
        self._win = {}

    def _window_file(self, k):
        if k not in self._win:
            p = f"{self.path[:-4]}_w{k}.npz"
            self._win[k] = np.load(p) if os.path.exists(p) else None
        return self._win[k]

    def __getitem__(self, key):
        if key in self.main.files:
            return self.main[key]
        if key.startswith("w") and "_" in key and key[1:key.index("_")].isdigit():
            f = self._window_file(int(key[1:key.index("_")]))
            if f is not None and key in f.files:
                return f[key]
        raise KeyError(key)

    def __contains__(self, key):
        try:
            self[key]
            return True
        except KeyError:
            return False

    @property
    def files(self):
        out = list(self.main.files)
        for k in range(len(self.main["window_starts"]) if "window_starts" in self.main.files else 0):
            f = self._window_file(k)
            if f is not None:
                out += [x for x in f.files if x not in out]
        return out


def load(path):
    return Probe(path)
