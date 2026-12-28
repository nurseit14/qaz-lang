"""кесте: Parquet кестелерін оқу (Hugging Face деректер жиындары осы пішімде)."""


def бағанды_оқы(жол, баған):
    import pyarrow.parquet as _pq
    return _pq.read_table(жол, columns=[баған]).column(баған).to_pylist()
