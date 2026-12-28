"""параллель: бірнеше процессор ядросында қатар өңдеу."""
import multiprocessing as _mp
import os as _os


def ядро_саны():
    return len(_os.sched_getaffinity(0)) if hasattr(_os, "sched_getaffinity") else _os.cpu_count()


class Бассейн:
    """Жұмысшы процестер бассейні. Linux-та fork арқылы ашылады, сондықтан жұмысшылар
    ата-процестің жадындағы нысандарды (мысалы, токенизаторды) көшірмей көреді."""

    def __init__(self, жұмысшылар=None):
        self._жұмысшылар = жұмысшылар or ядро_саны()
        контекст = _mp.get_context("fork") if hasattr(_os, "fork") else _mp.get_context()
        self._бассейн = None if self._жұмысшылар <= 1 else контекст.Pool(self._жұмысшылар)

    def бейнеле(self, функция, элементтер, бума=64):
        """Ретін сақтап, функцияны әр элементке қолдану (жалқау итератор)."""
        if self._бассейн is None:
            return map(функция, элементтер)
        return self._бассейн.imap(функция, элементтер, chunksize=бума)

    def жап(self):
        if self._бассейн is not None:
            self._бассейн.close()
            self._бассейн.join()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.жап()
