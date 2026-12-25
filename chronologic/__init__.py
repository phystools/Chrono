"""ChronoLogic — Hardware-Roofline Multi-Vendor GPU Physics Simulator & Embodied-AI SDK.

First-class ``chronologic`` namespace package for **ChronoLogic** (``phystools/ChronoLogic``).
All submodules (``chronologic.physics``, ``chronologic.render``, ``chronologic.blas``,
``chronologic.ml_ops``, ``chronologic.vm``, ``chronologic.policies``,
``chronologic.model_zoo``, ``chronologic.importers``, ``chronologic.gym_env``,
``chronologic.soft_gpu``, ``chronologic.torch_bridge``, ``chronologic.isa.*``, etc.)
resolve to the **exact same module object** as ``chrono.<submodule>`` (single module
identity, single native DLL/HSACO handle, zero double-execution) while preserving 100%
backwards compatibility for ``import chrono`` and zero eager ``torch`` import.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
import types
from typing import Any, Sequence

import chrono as _chrono

_ALIAS_PREFIX = "chronologic."
_TARGET_PREFIX = "chrono."


class _SubmoduleAliasLoader(importlib.abc.Loader):
    """Loader aliasing ``chronologic.<submod>`` directly to ``chrono.<submod>``."""

    def __init__(
        self,
        target_name: str,
        target_spec: importlib.machinery.ModuleSpec | None = None,
    ) -> None:
        self._target_name = target_name
        self._target_spec = target_spec

    def create_module(
        self, spec: importlib.machinery.ModuleSpec
    ) -> types.ModuleType | None:
        # Return None so importlib creates a throwaway placeholder and never
        # mutates __name__/__spec__/__cached__/__path__ on the canonical
        # ``chrono.*`` module object (even transiently or under ``python -B``).
        return None

    def exec_module(self, module: types.ModuleType) -> None:
        real_mod = importlib.import_module(self._target_name)
        sys.modules[module.__name__] = real_mod

    def get_code(self, fullname: str) -> Any:
        loader = self._target_spec.loader if self._target_spec is not None else None
        if loader is not None and hasattr(loader, "get_code"):
            return loader.get_code(self._target_name)
        return None

    def get_source(self, fullname: str) -> Any:
        loader = self._target_spec.loader if self._target_spec is not None else None
        if loader is not None and hasattr(loader, "get_source"):
            return loader.get_source(self._target_name)
        return None


class _SubmoduleAliasFinder(importlib.abc.MetaPathFinder):
    """Lightweight ``sys.meta_path`` finder aliasing ``chronologic.*`` -> ``chrono.*``."""

    _chronologic_alias_finder = True

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None = None,
        target: types.ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if not fullname.startswith(_ALIAS_PREFIX):
            return None

        target_name = _TARGET_PREFIX + fullname[len(_ALIAS_PREFIX) :]
        existing = sys.modules.get(target_name)
        target_spec: importlib.machinery.ModuleSpec | None = None
        if existing is not None:
            target_spec = getattr(existing, "__spec__", None)
            is_pkg = hasattr(existing, "__path__")
            origin = target_spec.origin if target_spec is not None else None
            search_locs = (
                list(target_spec.submodule_search_locations)
                if target_spec is not None and target_spec.submodule_search_locations is not None
                else (list(existing.__path__) if is_pkg else None)
            )
        else:
            try:
                target_spec = importlib.util.find_spec(target_name)
            except (ImportError, ValueError):
                return None
            if target_spec is None:
                return None
            is_pkg = target_spec.submodule_search_locations is not None
            origin = target_spec.origin
            search_locs = (
                list(target_spec.submodule_search_locations)
                if is_pkg and target_spec.submodule_search_locations is not None
                else None
            )

        spec = importlib.machinery.ModuleSpec(
            fullname,
            _SubmoduleAliasLoader(target_name, target_spec),
            origin=origin,
            is_package=is_pkg,
        )
        if is_pkg and search_locs is not None:
            spec.submodule_search_locations = search_locs
        return spec


def _install_alias_finder() -> None:
    # Deduplicate across importlib.reload(chronologic) using a marker attribute
    # rather than isinstance(), since reload redefines the finder class object.
    sys.meta_path[:] = [
        finder
        for finder in sys.meta_path
        if not getattr(finder, "_chronologic_alias_finder", False)
    ]
    sys.meta_path.insert(0, _SubmoduleAliasFinder())


_install_alias_finder()

__version__: str = _chrono.__version__
__all__: list[str] = list(_chrono.__all__)

_LAZY_TORCH_MODELS = frozenset(getattr(_chrono, "_LAZY_TORCH_MODELS", ()))

# Re-export all eager public symbols without triggering lazy torch model loads.
for _sym in _chrono.__all__:
    if _sym in _LAZY_TORCH_MODELS:
        continue
    if _sym in _chrono.__dict__:
        _val = _chrono.__dict__[_sym]
        globals()[_sym] = _val
        if isinstance(_val, types.ModuleType):
            _mod_name = getattr(_val, "__name__", "")
            if _mod_name.startswith(_TARGET_PREFIX):
                sys.modules.setdefault(_ALIAS_PREFIX + _mod_name[len(_TARGET_PREFIX) :], _val)

# Also expose any extra non-private eager symbols exported in chrono.__dict__
# (excluding submodules so `import chronologic.<submod>` flows cleanly through the finder
# and populates sys.modules consistently).
for _sym, _val in _chrono.__dict__.items():
    if _sym.startswith("_") or _sym in globals() or _sym in _LAZY_TORCH_MODELS:
        continue
    if isinstance(_val, types.ModuleType):
        continue
    globals()[_sym] = _val


def __getattr__(name: str) -> Any:
    if name in _LAZY_TORCH_MODELS:
        val = getattr(_chrono, name)
        globals()[name] = val
        return val
    if name in _chrono.__dict__:
        val = _chrono.__dict__[name]
        if isinstance(val, types.ModuleType):
            mod_name = getattr(val, "__name__", "")
            if mod_name.startswith(_TARGET_PREFIX):
                sys.modules.setdefault(_ALIAS_PREFIX + mod_name[len(_TARGET_PREFIX) :], val)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
