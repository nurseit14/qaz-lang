"""кесте: Parquet кестелерін оқу және жазу (Hugging Face деректер жиындары осы пішімде)."""


def бағанды_оқы(жол, баған):
    import pyarrow.parquet as _pq
    return _pq.read_table(жол, columns=[баған]).column(баған).to_pylist()


def бағандар(жол):
    import pyarrow.parquet as _pq
    return _pq.ParquetFile(жол).schema_arrow.names


def жолдар_саны(жол):
    import pyarrow.parquet as _pq
    return _pq.ParquetFile(жол).metadata.num_rows


def бумалап_оқы(жол, баған, бума=4096):
    """Үлкен файлды жадқа толық жүктемей, бір бағанды бума-бумамен оқу."""
    import pyarrow.parquet as _pq
    файл = _pq.ParquetFile(жол)
    for топ in файл.iter_batches(batch_size=бума, columns=[баған]):
        yield топ.column(0).to_pylist()


class Жазғыш:
    """Жолдарды бөліп-бөліп Parquet файлына жазу (zstd сығуымен)."""

    def __init__(self, жол, бағандар, бума=20000):
        self.жол = жол
        self.бағандар = list(бағандар)
        self.бума = бума
        self._деректер = {б: [] for б in self.бағандар}
        self._жазғыш = None
        self.саны = 0

    def қос(self, **мәндер):
        for б in self.бағандар:
            self._деректер[б].append(мәндер[б])
        self.саны += 1
        if len(self._деректер[self.бағандар[0]]) >= self.бума:
            self._төк()

    def _төк(self):
        import pyarrow as _pa
        import pyarrow.parquet as _pq
        if not self._деректер[self.бағандар[0]]:
            return
        кесте = _pa.table(self._деректер)
        if self._жазғыш is None:
            self._жазғыш = _pq.ParquetWriter(self.жол, кесте.schema, compression="zstd")
        self._жазғыш.write_table(кесте)
        self._деректер = {б: [] for б in self.бағандар}

    def жап(self):
        self._төк()
        if self._жазғыш is not None:
            self._жазғыш.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.жап()


def үтірлі_жолдар(жол):
    """CSV файлының жолдары, әрқайсысы сөздік ретінде (бағандар атымен). Өте ұзын өрістерге рұқсат."""
    import csv as _csv
    import sys as _sys
    _csv.field_size_limit(_sys.maxsize)
    with open(жол, encoding="utf-8", errors="replace", newline="") as ф:
        yield from _csv.DictReader(ф)


def табты_жолдар(жол):
    """TSV файлының жолдары, әрқайсысы сөздік ретінде."""
    import csv as _csv
    with open(жол, encoding="utf-8", errors="replace", newline="") as ф:
        yield from _csv.DictReader(ф, delimiter="\t", quoting=_csv.QUOTE_NONE)
