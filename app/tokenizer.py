import re

_TERMS = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]+")


def tokens(text: str) -> list[str]:
    output = []
    for run in _TERMS.findall(text.lower()):
        if run.isascii():
            output.append(run)
        else:
            output.extend(run[i : i + 2] for i in range(len(run) - 1))
    return output
