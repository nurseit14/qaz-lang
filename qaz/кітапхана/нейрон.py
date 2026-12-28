"""нейрон: қозғалтқышты (backend) таңдайды.

QAZ_ҚОЗҒАЛТҚЫШ айнымалысы:
    "өз"   — Qaz тілінде жазылған автоград (numpy, орталық процессор)
    "алау" — PyTorch (GPU болса, GPU-да)
Әдепкі: PyTorch орнатылған болса "алау", әйтпесе "өз".
"""
import importlib
import os
import sys

_таңдау = os.environ.get("QAZ_ҚОЗҒАЛТҚЫШ") or os.environ.get("QAZ_BACKEND")
if not _таңдау:
    try:
        import torch  # noqa: F401
        _таңдау = "алау"
    except ImportError:
        _таңдау = "өз"
if _таңдау not in ("өз", "алау"):
    raise ValueError(f"Белгісіз қозғалтқыш: {_таңдау!r} («өз» немесе «алау» болуы керек)")

_модуль = importlib.import_module("нейрон_" + _таңдау)
sys.modules[__name__] = _модуль
