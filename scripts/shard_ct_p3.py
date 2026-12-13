"""Prepare disjoint Colab queues before launch, or validate and merge downloads."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from scripts.build_ct_p3_colab import source
from scripts.run_ct_v2_fair import digest, check, CFG


def partition(count):
    if not 1 <= count <= 6:
        raise ValueError("use one to six runtimes")
    return [list(range(i, 6, count)) for i in range(count)]


def expected(folds):
    return {f"{task}_{i}_{seed}_{family}_{drop}.pt"
            for task in ("five","three") for i in folds for seed in CFG["seeds"]
            for family in (CFG["families"][:2] if task=="five" else CFG["families"])
            for drop in ([0,1] if task=="five" else [0])}


def generate(payload, out, count):
    sha = digest(payload)
    check(sha=="2ba954f5fe107080ae9a50ffdd56c9d7b20e83d8db83402e8b4381bd2682f909", "payload")
    for folds in partition(count):
        name = "p3_maps_" + "".join(map(str,folds))
        code = source()+f"""
import hashlib, io, shutil
from google.colab import files
assert torch.cuda.is_available()
blob, = files.upload().values()
assert hashlib.sha256(blob).hexdigest() == '{sha}'
with np.load(io.BytesIO(blob)) as data:
    run_queue(runtime, data, '{name}', folds={folds})
files.download(shutil.make_archive('{name}', 'zip', '{name}'))
"""
        compile(code, name, "exec")
        book = dict(nbformat=4, nbformat_minor=0, metadata=dict(accelerator="GPU",
                    kernelspec=dict(name="python3", display_name="Python 3")),
                    cells=[dict(cell_type="code", metadata={}, execution_count=None,
                                outputs=[], source=code.splitlines(True))])
        with (out/(name+".ipynb")).open("x") as stream:
            json.dump(book, stream)


def merge(inputs, output):
    names = set()
    for path in inputs:
        with ZipFile(path) as src:
            entries = src.namelist()
            check(len(entries)==len(set(entries)) and not names.intersection(entries), "overlap")
            check(src.testzip() is None, "checksum")
            names.update(entries)
    check(names==expected(range(6)), "missing or unexpected jobs")
    with ZipFile(output, "x") as dst:
        for path in inputs:
            with ZipFile(path) as src:
                for name in src.namelist():
                    dst.writestr(name, src.read(name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--runtimes", type=int)
    args = parser.parse_args()
    if args.runtimes is None:
        merge(args.inputs, args.output)
    else:
        payload, = args.inputs
        generate(payload, args.output, args.runtimes)
