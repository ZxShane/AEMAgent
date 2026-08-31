"""Core AEMAgent components with lazy imports for lightweight CLI startup."""

from importlib import import_module

__all__ = ["MoviePyStreamingDetector", "QwenOmniVideoReflector", "SemanticGraphAgent"]


def __getattr__(name):
    modules = {
        "MoviePyStreamingDetector": (".dino", "MoviePyStreamingDetector"),
        "QwenOmniVideoReflector": (".omni", "QwenOmniVideoReflector"),
        "SemanticGraphAgent": (".llm", "SemanticGraphAgent"),
    }
    if name not in modules:
        raise AttributeError(name)
    module_name, attribute = modules[name]
    return getattr(import_module(module_name, __name__), attribute)
