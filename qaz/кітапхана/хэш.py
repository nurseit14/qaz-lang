"""хэш: тұрақты хэштер. Python-ның hash() әр процесте әртүрлі, ал бұлар әрқашан бірдей,
сондықтан әр Kaggle сеансында есептелген қолтаңбаларды бір-бірімен салыстыруға болады."""
import functools as _ft
import hashlib as _hl


def мд5(мәтін):
    return _hl.md5(мәтін.encode("utf-8")).hexdigest()


@_ft.lru_cache(maxsize=2_000_000)
def сөз_хэші(сөз):
    """64-биттік тұрақты хэш (blake2b), жиі кездесетін сөздер кэште."""
    return int.from_bytes(_hl.blake2b(сөз.encode("utf-8"), digest_size=8).digest(), "little")
