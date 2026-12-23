"""Construction change-order extraction pipeline."""

__all__ = ["extract_from_file", "extract_from_text"]


def __getattr__(name: str):
    if name in ("extract_from_file", "extract_from_text"):
        from app import extractor

        return getattr(extractor, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
