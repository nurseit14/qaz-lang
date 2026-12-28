"""жсон: JSON файлдарын оқу және жазу."""
import json as _json


def жүкте(жол):
    with open(жол, encoding="utf-8") as ф:
        return _json.load(ф)


def сақта(жол, мән):
    with open(жол, "w", encoding="utf-8") as ф:
        _json.dump(мән, ф, ensure_ascii=False, indent=1)


def мәтінге(мән):
    return _json.dumps(мән, ensure_ascii=False)


def мәтіннен(мәтін):
    return _json.loads(мәтін)
