"""файлдар: файл жүйесімен жұмыс."""
import glob as _glob
import os as _os
import shutil as _shutil


def бар_ма(жол):
    return _os.path.exists(жол)


def қалта_жаса(жол):
    _os.makedirs(жол, exist_ok=True)


def тізім(жол="."):
    return sorted(_os.listdir(жол))


def іздеу(үлгі):
    return sorted(_glob.glob(үлгі, recursive=True))


def жалға(*бөліктер):
    return _os.path.join(*бөліктер)


def өлшемі(жол):
    return _os.path.getsize(жол)


def аты(жол):
    return _os.path.basename(жол)


def қалтасы(жол):
    return _os.path.dirname(жол)


def жой(жол):
    _os.remove(жол)


def атын_өзгерт(қайдан, қайда):
    _os.replace(қайдан, қайда)


def көшір(қайдан, қайда):
    _shutil.copy(қайдан, қайда)


def мәтінді_оқы(жол):
    with open(жол, encoding="utf-8") as ф:
        return ф.read()


def мәтінді_жаз(жол, мәтін):
    with open(жол, "w", encoding="utf-8") as ф:
        ф.write(мәтін)


def жолдарды_оқы(жол):
    """Үлкен файлды жол-жолымен оқу (жадқа толық жүктемей)."""
    with open(жол, encoding="utf-8", errors="replace") as ф:
        for жол_ in ф:
            yield жол_.rstrip("\n")


def сығылған_жолдар(жол):
    """.xz немесе .gz файлын ашпай, жол-жолымен оқу."""
    import gzip
    import lzma
    ашқыш = lzma.open if жол.endswith(".xz") else gzip.open
    with ашқыш(жол, "rt", encoding="utf-8", errors="replace") as ф:
        for жол_ in ф:
            yield жол_.rstrip("\n")
