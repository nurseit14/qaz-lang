"""хаб: Hugging Face деректер жиындарынан файлдарды тізімдеу және жүктеу.

huggingface_hub орнатылған болса (Kaggle-да бар), соны қолданады; әйтпесе ашық HTTP API.
Жабық (gated) жиындар үшін HF_TOKEN орта айнымалысы керек.
"""
import fnmatch as _fn
import json as _json
import os as _os
import urllib.parse as _up
import urllib.request as _req

_НЕГІЗ = "https://huggingface.co"


def _токен():
    return _os.environ.get("HF_TOKEN") or _os.environ.get("HUGGING_FACE_HUB_TOKEN")


def _сұрау(сілтеме):
    тақырып = {"User-Agent": "qaz-lang"}
    if _токен():
        тақырып["Authorization"] = "Bearer " + _токен()
    return _req.Request(сілтеме, headers=тақырып)


def файлдар_тізімі(репо, үлгі="*", нұсқа="main"):
    """Деректер жиынындағы үлгіге сай файлдар (мысалы "data/kaz_Cyrl/train/*.parquet")."""
    try:
        from huggingface_hub import HfApi
        барлығы = HfApi(token=_токен()).list_repo_files(репо, repo_type="dataset", revision=нұсқа)
    except ImportError:
        сілтеме = f"{_НЕГІЗ}/api/datasets/{репо}/tree/{_up.quote(нұсқа, safe='')}?recursive=1"
        барлығы = []
        while сілтеме:
            with _req.urlopen(_сұрау(сілтеме)) as жауап:
                барлығы += [ж["path"] for ж in _json.load(жауап) if ж["type"] == "file"]
                келесі = жауап.headers.get("Link", "")
                сілтеме = келесі.split(";")[0].strip("<> ") if 'rel="next"' in келесі else None
    return sorted(ф for ф in барлығы if _fn.fnmatch(ф, үлгі))


def жүкте(репо, файл, қалта, нұсқа="main"):
    """Бір файлды қалтаға жүктеу; жол қайтарады."""
    жол = _os.path.join(қалта, файл.replace("/", "__"))
    if _os.path.exists(жол):
        return жол
    _os.makedirs(қалта, exist_ok=True)
    сілтеме = f"{_НЕГІЗ}/datasets/{репо}/resolve/{_up.quote(нұсқа, safe='')}/{_up.quote(файл)}"
    уақытша = жол + ".жүктелуде"
    for әрекет in range(5):
        try:
            with _req.urlopen(_сұрау(сілтеме), timeout=120) as жауап, open(уақытша, "wb") as ф:
                while True:
                    бөлік = жауап.read(1 << 22)
                    if not бөлік:
                        break
                    ф.write(бөлік)
            break
        except OSError:
            if әрекет == 4:
                raise
            import time
            time.sleep(5 * (әрекет + 1))
    _os.replace(уақытша, жол)
    return жол
