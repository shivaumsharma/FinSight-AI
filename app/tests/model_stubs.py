"""Stand-ins for the model packages that CI leaves out to stay small. Import this before app code that needs them.
Real packages are used when they are installed."""

import importlib.util
import sys
from importlib.machinery import ModuleSpec
from types import ModuleType

_PACKAGES = {
    "chromadb": (),
    "sentence_transformers": ("SentenceTransformer", "CrossEncoder"),
    "transformers": ("pipeline",),
}

for _name, _attributes in _PACKAGES.items():
    if _name not in sys.modules and importlib.util.find_spec(_name) is None:
        _module = ModuleType(_name)
        _module.__spec__ = ModuleSpec(_name, None)  # find_spec fails on a loaded module without one
        for _attribute in _attributes:
            setattr(_module, _attribute, object)
        sys.modules[_name] = _module
