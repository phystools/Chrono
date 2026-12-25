"""Tests for the first-class ``chronologic`` package alias over ``chrono``."""

from __future__ import annotations

import importlib
import os
import pathlib
import subprocess
import sys
import types

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

CORE_SUBMODULES = [
    "physics",
    "render",
    "blas",
    "ml_ops",
    "vm",
    "policies",
    "model_zoo",
    "importers",
    "gym_env",
    "soft_gpu",
    "torch_bridge",
    "isa",
    "isa.nvidia_isa",
    "isa.ptx_to_rdna2",
    "studio",
    "convert_cli",
]


def _run_clean_python(code: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + existing if existing else "")
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_version_and_class_identity() -> None:
    import chrono
    import chronologic

    assert chronologic.__version__ == "4.3.0"
    assert chrono.__version__ == "4.3.0"
    assert chronologic.__version__ == chrono.__version__
    assert chronologic.ChronoBLAS is chrono.ChronoBLAS
    assert chronologic.ChronoPhysics is chrono.ChronoPhysics
    assert chronologic.ChronoPPO is chrono.ChronoPPO
    assert chronologic.ChronoMLOps is chrono.ChronoMLOps
    assert chronologic.ChronoVM is chrono.ChronoVM
    assert chronologic.ChronoRendererGPU is chrono.ChronoRendererGPU
    assert chronologic.ChronoDR is chrono.ChronoDR
    assert chronologic.ChronoSoftBodyGPU is chrono.ChronoSoftBodyGPU
    assert chronologic.ChronoClothGPU is chrono.ChronoClothGPU
    assert chronologic.extract_mujoco_model is chrono.extract_mujoco_model
    assert chronologic.make_env is chrono.make_env
    assert set(chrono.__all__) <= set(chronologic.__all__)
    assert "ConvShift2d" in dir(chronologic)
    assert "ChronoLinearScanBlock" in dir(chronologic)


@pytest.mark.parametrize("submod", CORE_SUBMODULES)
def test_submodule_single_identity(submod: str) -> None:
    alias_mod = importlib.import_module(f"chronologic.{submod}")
    canon_mod = importlib.import_module(f"chrono.{submod}")

    assert alias_mod is canon_mod
    assert sys.modules[f"chronologic.{submod}"] is sys.modules[f"chrono.{submod}"]
    assert canon_mod.__name__ == f"chrono.{submod}"
    assert canon_mod.__spec__ is not None
    assert canon_mod.__spec__.name == f"chrono.{submod}"


def test_nested_from_imports_and_attr_identity() -> None:
    from chrono.blas import ChronoBLAS as CanonBLAS
    from chrono.isa import nvidia_isa as canon_nvidia_isa
    from chrono.isa import ptx_to_rdna2 as canon_ptx_to_rdna2
    from chrono.physics import ChronoPhysics as CanonPhysics
    from chronologic.blas import ChronoBLAS as AliasBLAS
    from chronologic.isa import nvidia_isa as alias_nvidia_isa
    from chronologic.isa import ptx_to_rdna2 as alias_ptx_to_rdna2
    from chronologic.physics import ChronoPhysics as AliasPhysics

    assert AliasBLAS is CanonBLAS
    assert AliasPhysics is CanonPhysics
    assert alias_nvidia_isa is canon_nvidia_isa
    assert alias_ptx_to_rdna2 is canon_ptx_to_rdna2


def test_zero_eager_torch_in_clean_subprocess() -> None:
    script = """
import sys
import chronologic
import chronologic.physics
import chronologic.render
import chronologic.blas
import chronologic.ml_ops
import chronologic.vm
import chronologic.policies
import chronologic.model_zoo
import chronologic.importers
import chronologic.gym_env
import chronologic.soft_gpu
import chronologic.torch_bridge
import chronologic.isa
import chronologic.isa.nvidia_isa
import chronologic.isa.ptx_to_rdna2

assert chronologic.__version__ == "4.3.0", chronologic.__version__
assert "torch" not in sys.modules, "torch was eagerly imported!"

import chrono
assert chronologic.ChronoBLAS is chrono.ChronoBLAS
assert chronologic.physics is chrono.physics
assert chronologic.isa.nvidia_isa is chrono.isa.nvidia_isa
assert chronologic.isa.ptx_to_rdna2 is chrono.isa.ptx_to_rdna2
assert sys.modules["chronologic.blas"] is sys.modules["chrono.blas"]
assert sys.modules["chronologic.isa.nvidia_isa"] is sys.modules["chrono.isa.nvidia_isa"]
assert sys.modules["chronologic.isa.ptx_to_rdna2"] is sys.modules["chrono.isa.ptx_to_rdna2"]
assert chrono.isa.nvidia_isa.__spec__.name == "chrono.isa.nvidia_isa"
print("CLEAN_ZERO_TORCH_OK")
"""
    res = _run_clean_python(script)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "CLEAN_ZERO_TORCH_OK" in res.stdout


def test_lazy_torch_models_access() -> None:
    torch = pytest.importorskip("torch")
    assert torch is not None

    import chrono
    import chronologic

    assert chronologic.ConvShift2d is chrono.ConvShift2d
    assert chronologic.ChronoLinearScanBlock is chrono.ChronoLinearScanBlock

    from chronologic import ChronoLinearScanBlock, ConvShift2d

    assert ConvShift2d is chrono.ConvShift2d
    assert ChronoLinearScanBlock is chrono.ChronoLinearScanBlock


def test_missing_submodule_and_attr_errors() -> None:
    import chronologic

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("chronologic.does_not_exist_xyz")

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("chronologic.does_not_exist_xyz.nested")

    with pytest.raises(AttributeError):
        _ = chronologic.does_not_exist_symbol_xyz


def test_backwards_compat_chrono_first_in_clean_subprocess() -> None:
    script = """
import sys
import chrono
import chrono.physics
import chrono.isa.nvidia_isa
orig_phys_spec = chrono.physics.__spec__
orig_phys_cached = getattr(chrono.physics, "__cached__", None)
orig_isa_spec = chrono.isa.nvidia_isa.__spec__
import chronologic
import chronologic.physics
import chronologic.isa.nvidia_isa

assert "torch" not in sys.modules
assert chronologic.physics is chrono.physics
assert chronologic.isa.nvidia_isa is chrono.isa.nvidia_isa
assert chronologic.ChronoBLAS is chrono.ChronoBLAS
assert chrono.physics.__spec__ is orig_phys_spec
assert getattr(chrono.physics, "__cached__", None) == orig_phys_cached
assert chrono.isa.nvidia_isa.__spec__ is orig_isa_spec
print("BACKWARDS_COMPAT_OK")
"""
    res = _run_clean_python(script)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "BACKWARDS_COMPAT_OK" in res.stdout


def test_reload_deduplicates_meta_path_finder() -> None:
    import chronologic

    count_before = sum(
        1 for f in sys.meta_path if getattr(f, "_chronologic_alias_finder", False)
    )
    assert count_before == 1

    importlib.reload(chronologic)
    importlib.reload(chronologic)

    count_after = sum(
        1 for f in sys.meta_path if getattr(f, "_chronologic_alias_finder", False)
    )
    assert count_after == 1

    import chrono.physics
    import chronologic.physics

    assert chronologic.physics is chrono.physics


def test_synthetic_sys_modules_entry_with_none_spec() -> None:
    import chronologic

    synth_target = "chrono._test_synth"
    synth_alias = "chronologic._test_synth"
    synth_mod = types.ModuleType(synth_target)
    synth_mod.SENTINEL = 4242  # type: ignore[attr-defined]
    assert synth_mod.__spec__ is None

    sys.modules[synth_target] = synth_mod
    try:
        imported = importlib.import_module(synth_alias)
        assert imported is synth_mod
        assert sys.modules[synth_alias] is synth_mod
        assert imported.SENTINEL == 4242  # type: ignore[attr-defined]
        assert synth_mod.__spec__ is None
    finally:
        sys.modules.pop(synth_alias, None)
        sys.modules.pop(synth_target, None)
        if hasattr(chronologic, "_test_synth"):
            delattr(chronologic, "_test_synth")


def test_dont_write_bytecode_no_spec_or_cached_mutation() -> None:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + existing if existing else "")
    script = """
import sys
import chrono.physics
orig_spec = chrono.physics.__spec__
orig_cached = getattr(chrono.physics, "__cached__", None)
import chronologic.physics
assert chronologic.physics is chrono.physics
assert chrono.physics.__spec__ is orig_spec
assert getattr(chrono.physics, "__cached__", None) == orig_cached
assert "torch" not in sys.modules
print("PY_B_OK")
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "PY_B_OK" in res.stdout
