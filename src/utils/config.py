import yaml
from pathlib import Path


class _DotDict:
    def __init__(self, d):
        for k, v in d.items():
            setattr(self, k, _DotDict(v) if isinstance(v, dict) else v)

    def __repr__(self):
        return str(self.__dict__)


def load_config(path: str = None) -> _DotDict:
    if path is None:
        root = Path(__file__).parent.parent.parent
        path = root / "config" / "config.yaml"
    with open(path, "r") as f:
        raw = yaml.safe_load(f)
    return _DotDict(raw)
