from importlib import import_module
from .recommender import Recommender

_MODEL_MODULES = {
     "MF": ".mf",
}

__all__ = [
     "Recommender",
     *_MODEL_MODULES,
]

def __getattr__(name):
     module_name = _MODEL_MODULES.get(name)
     if module_name is None:
          raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

     model = getattr(import_module(module_name, __name__), name)
     globals()[name] = model
     return model