import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("DEV", "PYTHON")

from tinygrad import Tensor

def fmt(v):
    fv = float(v)
    if fv != fv:
        return "nan"
    if fv == float("inf"):
        return "inf"
    if fv == float("-inf"):
        return "-inf"
    return f"{fv:.12f}"

def show(tag, val):
    x = Tensor([val])
    y = (1 + x).log()
    print(tag, "y", fmt(y.item()), "dtype", y.dtype, "n", 1)

if __name__ == "__main__":
    show("tiny", 1e-8)
    show("neg", -1e-8)
    show("micro", 1e-6)
    show("fine", 1e-4)
    show("half", 0.5)
    show("ten", 10.0)
    show("far", 1e20)
    show("zero", 0.0)
