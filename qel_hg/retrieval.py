"""Native candidate-specific retrieval; strict DM/MS masking precedes selection."""
import ctypes
import hashlib
import json
import subprocess
from pathlib import Path
import numpy as np

def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def pack(triples, sizes):
    triples = np.asarray(triples, dtype=np.int64)
    return (triples[..., 0] * sizes[1] + triples[..., 1]) * sizes[2] + triples[..., 2]


def unpack(keys, sizes):
    keys = np.asarray(keys, dtype=np.int64)
    return np.column_stack((keys // (sizes[1] * sizes[2]), keys // sizes[2] % sizes[1], keys % sizes[2]))



class FactIndex:
    def __init__(self, facts, sizes, seed, build_folder):
        self.facts = np.ascontiguousarray(facts, dtype=np.int64)
        self.sizes = np.ascontiguousarray(sizes, dtype=np.int64)
        if self.facts.ndim != 2 or self.facts.shape[1] != 3 or not len(self.facts):
            raise ValueError('Facts must be a nonempty [N,3] matrix')
        if np.any(self.facts < 0) or np.any(self.facts >= self.sizes):
            raise ValueError('Fact indices outside entity bounds')
        if len(np.unique(pack(self.facts, self.sizes))) != len(self.facts):
            raise ValueError('Duplicate source facts')
        build_folder = Path(build_folder)
        build_folder.mkdir(parents=True, exist_ok=True)
        source = Path(__file__).with_name('native.cpp')
        library = build_folder / f'fact_index_{fingerprint(source)[:16]}.so'
        if not library.exists():
            subprocess.run(['g++', '-std=c++17', '-O3', '-fPIC', '-shared', '-fopenmp',
                            str(source), '-o', str(library)], check=True, capture_output=True, text=True)
        self.library = ctypes.CDLL(str(library))
        pointer = ctypes.c_void_p
        self.library.tc_create.argtypes = [pointer, ctypes.c_int, pointer, ctypes.c_int]
        self.library.tc_create.restype = pointer
        self.library.tc_destroy.argtypes = [pointer]
        self.library.tc_retrieve.argtypes = [pointer, pointer, ctypes.c_int, ctypes.c_int, ctypes.c_int, pointer]
        self.library.tc_retrieve_blocked.argtypes = [pointer, pointer, ctypes.c_int, ctypes.c_int,
                                                    ctypes.c_int, pointer, ctypes.c_int, pointer]
        self.handle = self.library.tc_create(self.facts.ctypes.data, len(self.facts), self.sizes.ctypes.data, seed)
        self.library_path = library

    def retrieve(self, queries, width=64, threads=8, output=None, blocked=None):
        queries = np.ascontiguousarray(queries, dtype=np.int64)
        if queries.ndim != 2 or queries.shape[1] != 3 or np.any(queries < 0) or np.any(queries >= self.sizes):
            raise ValueError('Invalid retrieval queries')
        if width < 1 or threads < 1:
            raise ValueError('Invalid retrieval budget')
        if output is None:
            output = np.empty((len(queries), width), dtype=np.int32)
        if output.dtype != np.int32 or output.shape != (len(queries), width) or not output.flags.c_contiguous:
            raise ValueError('Invalid retrieval output buffer')
        if blocked is None:
            self.library.tc_retrieve(self.handle, queries.ctypes.data, len(queries), width, threads, output.ctypes.data)
        else:
            blocked = np.ascontiguousarray(blocked, dtype=np.int64)
            if np.any(blocked < 0) or np.any(blocked >= len(self.facts)):
                raise ValueError('Invalid blocked fact IDs')
            self.library.tc_retrieve_blocked(self.handle, queries.ctypes.data, len(queries), width, threads,
                                             blocked.ctypes.data, len(blocked), output.ctypes.data)
        return output

    def close(self):
        if getattr(self, 'handle', None):
            self.library.tc_destroy(self.handle)
            self.handle = None

    def __del__(self):
        self.close()


class StrictRelationIndex(FactIndex):
    def __init__(self, *arguments, **keywords):
        super().__init__(*arguments, **keywords)
        pointer = ctypes.c_void_p
        self.library.tc_retrieve_relations.argtypes = [pointer, pointer, ctypes.c_int, ctypes.c_int,
                                                      ctypes.c_int, pointer, ctypes.c_int, pointer]

    def retrieve(self, queries, width=64, threads=8, output=None, blocked=None):
        queries = np.ascontiguousarray(queries, dtype=np.int64)
        if queries.ndim != 2 or queries.shape[1] != 3 or np.any(queries < 0) or np.any(queries >= self.sizes):
            raise ValueError('Invalid retrieval queries')
        if width < 1 or threads < 1:
            raise ValueError('Invalid retrieval budget')
        if output is None:
            output = np.empty((len(queries), width), dtype=np.int32)
        if output.dtype != np.int32 or output.shape != (len(queries), width) or not output.flags.c_contiguous:
            raise ValueError('Invalid retrieval output buffer')
        blocked = np.ascontiguousarray([] if blocked is None else blocked, dtype=np.int64)
        if np.any(blocked < 0) or np.any(blocked >= len(self.facts)):
            raise ValueError('Invalid blocked fact IDs')
        self.library.tc_retrieve_relations(self.handle, queries.ctypes.data, len(queries), width, threads,
                                          blocked.ctypes.data, len(blocked), output.ctypes.data)
        return output
