"""үлгі: тұрақты өрнектер (regex)."""
import re as _re


def бәрін_тап(үлгі, мәтін):
    return _re.findall(үлгі, мәтін)


def алмастыр(үлгі, неге, мәтін):
    return _re.sub(үлгі, неге, мәтін)


def бөлшекте(үлгі, мәтін):
    return _re.split(үлгі, мәтін)


def сәйкес_пе(үлгі, мәтін):
    return _re.fullmatch(үлгі, мәтін) is not None


def құрастыр(үлгі):
    """Жиі қолданылатын үлгіні алдын ала құрастыру: нәтиженің .бәрін_тап әдісі бар."""
    return _Үлгі(_re.compile(үлгі))


class _Үлгі:
    def __init__(self, r):
        self._r = r

    def бәрін_тап(self, мәтін):
        return self._r.findall(мәтін)

    def алмастыр(self, неге, мәтін):
        return self._r.sub(неге, мәтін)


КІШІ_ҮЛКЕН_ЕМЕС = _re.IGNORECASE


def бар_ма(үлгі, мәтін, жалаулар=0):
    """Мәтіннің ішінде үлгі кездесе ме (search)."""
    return _re.search(үлгі, мәтін, жалаулар) is not None


def саны(үлгі, мәтін):
    """Үлгі мәтінде неше рет кездеседі."""
    return sum(1 for _ in _re.finditer(үлгі, мәтін))
