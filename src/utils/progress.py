class _SimpleProgress:
    def __init__(self, iterable, desc: str | None = None, **_kwargs):
        self.iterable = iterable
        if desc:
            print(f"[INFO] {desc}")

    def __iter__(self):
        return iter(self.iterable)

    def __len__(self):
        return len(self.iterable)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def update(self, _count: int = 1) -> None:
        return None

    def set_postfix(self, **_kwargs) -> None:
        return None


try:
    from tqdm import tqdm
except ImportError:

    def tqdm(iterable=None, desc: str | None = None, **kwargs):
        return _SimpleProgress(iterable, desc=desc, **kwargs)
