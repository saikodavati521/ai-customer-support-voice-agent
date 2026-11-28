from importlib import import_module

__all__ = ["ksn_agent", "collection", "embedder"]


def __getattr__(name: str):
    """Load voice-agent resources only when they are requested."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    tools = import_module(".tools", __name__)
    value = getattr(tools, name)
    globals()[name] = value
    return value
