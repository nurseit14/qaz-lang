"""интернет: файлдарды жүктеп алу."""
import os as _os
import urllib.request as _req


def жүкте(сілтеме, жол, хабарла=True):
    if _os.path.exists(жол):
        return жол
    _os.makedirs(_os.path.dirname(жол) or ".", exist_ok=True)
    уақытша = жол + ".жүктелуде"

    def _барысы(блок, өлшем, барлығы):
        if хабарла and барлығы > 0 and блок % 500 == 0:
            print(f"\r  {min(100, блок * өлшем * 100 // барлығы)}%", end="", flush=True)

    _req.urlretrieve(сілтеме, уақытша, _барысы)
    _os.replace(уақытша, жол)
    if хабарла:
        print("\r  100%")
    return жол
