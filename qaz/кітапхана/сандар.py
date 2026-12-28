"""сандар: numpy үстіндегі қазақша жұқа қабат.

Qaz кодында латын атаулары болмайтындықтан, массивтермен жұмыс осы модуль арқылы жүреді.
"""
import numpy as _np

нақты32 = _np.float32
нақты64 = _np.float64
бүтін64 = _np.int64
бүтін16_таңбасыз = _np.uint16
шексіздік = _np.inf
пи = _np.pi


def массив(деректер, түрі=None):
    return _np.asarray(деректер, dtype=түрі)


def массив_па(а):
    return isinstance(а, (_np.ndarray, _np.generic))


def көшірме(а):
    return _np.array(а, copy=True)


def нөлдер(пішін, түрі=_np.float32):
    return _np.zeros(пішін, dtype=түрі)


def бірлер(пішін, түрі=_np.float32):
    return _np.ones(пішін, dtype=түрі)


def толтыр(пішін, мән, түрі=_np.float32):
    return _np.full(пішін, мән, dtype=түрі)


def нөлдер_сияқты(а):
    return _np.zeros_like(а)


def бірлер_сияқты(а):
    return _np.ones_like(а)


def тізбек(бастау, соңы=None, қадам=1, түрі=None):
    if соңы is None:
        return _np.arange(бастау, dtype=түрі)
    return _np.arange(бастау, соңы, қадам, dtype=түрі)


def пішін(а):
    return tuple(_np.shape(а))


def өлшемдер_саны(а):
    return _np.ndim(а)


def элементтер_саны(а):
    return int(_np.size(а))


def түрі(а):
    return _np.asarray(а).dtype


def түрлендір(а, түрі):
    return _np.asarray(а).astype(түрі)


def пішінін_өзгерт(а, пішін):
    return _np.reshape(а, пішін)


def ауыстыр(а, ось1=-2, ось2=-1):
    return _np.swapaxes(а, ось1, ось2)


def осьтерді_орналастыр(а, осьтер):
    return _np.transpose(а, осьтер)


def тарат(а, пішін):
    return _np.broadcast_to(а, пішін)


def қосынды(а, ось=None, сақта=False):
    return _np.sum(а, axis=ось, keepdims=сақта)


def орташа(а, ось=None, сақта=False):
    return _np.mean(а, axis=ось, keepdims=сақта)


def дисперсия(а, ось=None, сақта=False):
    return _np.var(а, axis=ось, keepdims=сақта)


def ең_үлкен(а, ось=None, сақта=False):
    return _np.max(а, axis=ось, keepdims=сақта)


def ең_кіші(а, ось=None, сақта=False):
    return _np.min(а, axis=ось, keepdims=сақта)


def ең_үлкен_орны(а, ось=None):
    return _np.argmax(а, axis=ось)


def экспонента(а):
    return _np.exp(а)


def логарифм(а):
    return _np.log(а)


def түбір(а):
    return _np.sqrt(а)


def танх(а):
    return _np.tanh(а)


def модуль(а):
    return _np.abs(а)


def ең_үлкені(а, б):
    return _np.maximum(а, б)


def қай_жерде(шарт, а, б):
    return _np.where(шарт, а, б)


def шекте(а, төмен, жоғары):
    return _np.clip(а, төмен, жоғары)


def матк(а, б):
    return _np.matmul(а, б)


def үшбұрыш_төмен(а, к=0):
    return _np.tril(а, k=к)


def біріктір(массивтер, ось=0):
    return _np.concatenate(массивтер, axis=ось)


def үйік(массивтер, ось=0):
    return _np.stack(массивтер, axis=ось)


def бөл(а, бөлік, ось=-1):
    return _np.split(а, бөлік, axis=ось)


def индекспен_қос(мақсат, индекстер, мәндер):
    """мақсат[индекстер] += мәндер (қайталанатын индекстермен де дұрыс)."""
    _np.add.at(мақсат, индекстер, мәндер)


def бірдей_ме(а, б, дәлдік=1e-5):
    return bool(_np.allclose(а, б, atol=дәлдік, rtol=дәлдік))


def мән(а):
    return _np.asarray(а).item()


def тізімге(а):
    return _np.asarray(а).tolist()


# ---- кездейсоқ сандар ----
_генератор = _np.random.default_rng(0)


def тұқым(сан):
    global _генератор
    _генератор = _np.random.default_rng(сан)


def қалыпты(пішін, орта=0.0, ауытқу=1.0, түрі=_np.float32):
    return _генератор.normal(орта, ауытқу, size=пішін).astype(түрі)


def біркелкі(пішін, төмен=0.0, жоғары=1.0, түрі=_np.float32):
    return _генератор.uniform(төмен, жоғары, size=пішін).astype(түрі)


def кездейсоқ_бүтін(төмен, жоғары, пішін=None):
    return _генератор.integers(төмен, жоғары, size=пішін)


def таңда(ықтималдықтар):
    """Ықтималдықтар бойынша бір индекс таңдау."""
    б = _np.asarray(ықтималдықтар, dtype=_np.float64)
    б = б / б.sum()
    return int(_генератор.choice(len(б), p=б))


# ---- файлдар ----
def сақта(жол, **массивтер):
    # Файл нысаны арқылы: numpy жолға «.npz» жалғауын өздігінен қоспауы үшін
    with open(жол, "wb") as ф:
        _np.savez(ф, **массивтер)


def жүкте(жол):
    with _np.load(жол) as деректер:
        return {к: деректер[к] for к in деректер.files}


def жадта_ашу(жол, түрі=_np.uint16):
    """Үлкен токен файлын жадқа толық жүктемей ашу."""
    return _np.memmap(жол, dtype=түрі, mode="r")


def файлға_жаз(а, жол, түрі=_np.uint16):
    _np.asarray(а, dtype=түрі).tofile(жол)


def сұрыпталған(а, ось=-1):
    return _np.sort(а, axis=ось)


def кездейсоқ_орын_ауыстыру(н):
    return _генератор.permutation(н)
