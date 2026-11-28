import importlib
import importlib.machinery
import importlib.util
import os
import sys
import tempfile

_NODE_KERNEL = None
_NODE_KERNEL_IMPORT_ERROR = None
_KERNEL_INFO = {"source": None, "path": None, "tag": None, "attempts": []}

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXT_NAME = "node_kernel"
_SOURCES = [
    "histogram_kernel.cu",
    "best_split_kernel.cu",
    "binner.cu",
    "predict.cu",
    "node_kernel.cpp",
]

_IMPORT_HINT = (
    "WarpGBM CUDA extension 'node_kernel' is not available. "
    "Build/install with CUDA-enabled PyTorch and CUDA toolkit, then run "
    "`python setup.py build_ext --inplace`, or provide a prebuilt .so under "
    "warpgbm/cuda/prebuilt/<tag>/, or make nvcc + ninja available for a JIT build, "
    "or nvcc + gcc for a setuptools build (no ninja needed)."
)

_SOURCE_CHOICES = ("auto", "inplace", "prebuilt", "jit", "build")

# Compiles the extension with setuptools, calling nvcc and g++ directly (no ninja). Run in a
# subprocess: setup() mutates global state and may call sys.exit.
_BUILD_SCRIPT = r"""
import sys
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
out, tmp, *sources = sys.argv[1:]
setup(name="node_kernel", ext_modules=[CUDAExtension("node_kernel", sources)],
      cmdclass={"build_ext": BuildExtension.with_options(use_ninja=False)},
      script_args=["build_ext", "--build-lib", out, "--build-temp", tmp])
"""
_BUILD_STAMP = "build_stamp.sha1"


def kernel_tag():
    """Tag identifying the environment a prebuilt kernel matches: torch<ver>-cu<ver>-cp<py>."""
    import torch

    torch_ver = torch.__version__.split("+")[0]
    cuda = torch.version.cuda
    cu = "cu" + cuda.replace(".", "") if cuda else "cpu"
    py = f"cp{sys.version_info.major}{sys.version_info.minor}"
    return f"torch{torch_ver}-{cu}-{py}"


def _load_so(path):
    """Loads an extension .so under the module name the package expects (PyInit_node_kernel)."""
    full_name = f"{__package__}.{_EXT_NAME}"
    loader = importlib.machinery.ExtensionFileLoader(full_name, path)
    spec = importlib.util.spec_from_file_location(full_name, path, loader=loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def _try_inplace():
    return importlib.import_module(f"{__package__}.{_EXT_NAME}"), None


def _try_prebuilt():
    tag = kernel_tag()
    directory = os.path.join(_HERE, "prebuilt", tag)
    if not os.path.isdir(directory):
        have = os.path.join(_HERE, "prebuilt")
        avail = sorted(os.listdir(have)) if os.path.isdir(have) else []
        raise ImportError(f"no prebuilt directory for tag '{tag}' (available: {avail or 'none'})")
    sos = sorted(f for f in os.listdir(directory) if f.endswith(".so"))
    if not sos:
        raise ImportError(f"no .so in {directory}")
    path = os.path.join(directory, sos[0])
    return _load_so(path), path


def _build_dir(tag):
    candidates = []
    if os.environ.get("WARPGBM_BUILD_DIR"):
        candidates.append(os.path.join(os.environ["WARPGBM_BUILD_DIR"], tag))
    candidates.append(os.path.join(os.path.expanduser("~"), ".cache", "warpgbm", tag))
    candidates.append(os.path.join(tempfile.gettempdir(), "warpgbm_build", tag))
    for c in candidates:
        try:
            os.makedirs(c, exist_ok=True)
            if os.access(c, os.W_OK):
                return c
        except OSError:
            continue
    raise ImportError(f"no writable build directory among {candidates}")


def _cuda_preamble():
    """Checks for nvcc and targets the current GPU unless TORCH_CUDA_ARCH_LIST is set."""
    import torch
    from torch.utils import cpp_extension

    if cpp_extension.CUDA_HOME is None:
        raise ImportError("nvcc not found (torch.utils.cpp_extension.CUDA_HOME is None)")
    if not os.environ.get("TORCH_CUDA_ARCH_LIST") and torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"


def _try_jit():
    import shutil

    from torch.utils import cpp_extension

    _cuda_preamble()
    if shutil.which("ninja") is None:
        # the pip 'ninja' package may only provide the binary next to the interpreter
        bindir = os.path.dirname(sys.executable)
        if os.path.exists(os.path.join(bindir, "ninja")):
            os.environ["PATH"] = bindir + os.pathsep + os.environ.get("PATH", "")
        else:
            raise ImportError("ninja not found on PATH")
    build_dir = _build_dir(kernel_tag())
    module = cpp_extension.load(
        name=_EXT_NAME,
        sources=[os.path.join(_HERE, s) for s in _SOURCES],
        build_directory=build_dir,
        verbose=os.environ.get("WARPGBM_VERBOSE_BUILD", "0") == "1",
    )
    return module, os.path.join(build_dir, f"{_EXT_NAME}.so")


def _built_sos(directory):
    return sorted(f for f in os.listdir(directory) if f.startswith(_EXT_NAME) and f.endswith(".so"))


def _try_build():
    """Compiles with setuptools (nvcc + g++, no ninja) into <build dir>/setuptools; reuses the
    result while the sources and TORCH_CUDA_ARCH_LIST are unchanged."""
    import hashlib
    import subprocess

    _cuda_preamble()
    build_dir = os.path.join(_build_dir(kernel_tag()), "setuptools")
    os.makedirs(build_dir, exist_ok=True)
    sources = [os.path.join(_HERE, s) for s in _SOURCES]
    digest = hashlib.sha1()
    for path in sources:
        with open(path, "rb") as f:
            digest.update(f.read())
    digest.update(os.environ.get("TORCH_CUDA_ARCH_LIST", "").encode())
    digest = digest.hexdigest()

    stamp_path = os.path.join(build_dir, _BUILD_STAMP)
    sos = _built_sos(build_dir)
    stamp = None
    if os.path.exists(stamp_path):
        with open(stamp_path) as f:
            stamp = f.read().strip()
    if sos and stamp == digest:
        path = os.path.join(build_dir, sos[0])
        return _load_so(path), path

    for f in sos:
        os.remove(os.path.join(build_dir, f))
    if os.path.exists(stamp_path):
        os.remove(stamp_path)
    verbose = os.environ.get("WARPGBM_VERBOSE_BUILD", "0") == "1"
    result = subprocess.run(
        [sys.executable, "-c", _BUILD_SCRIPT, build_dir, os.path.join(build_dir, "tmp"), *sources],
        cwd=build_dir,
        capture_output=not verbose,
        text=True,
    )
    if result.returncode != 0:
        tail = ((result.stdout or "") + (result.stderr or ""))[-2000:]
        raise ImportError(f"setuptools build failed (exit {result.returncode}) in {build_dir}:\n{tail}")
    sos = _built_sos(build_dir)
    if not sos:
        raise ImportError(f"setuptools build produced no {_EXT_NAME}*.so in {build_dir}")
    with open(stamp_path, "w") as f:
        f.write(digest + "\n")
    path = os.path.join(build_dir, sos[0])
    return _load_so(path), path


_LOADERS = {"inplace": _try_inplace, "prebuilt": _try_prebuilt, "jit": _try_jit, "build": _try_build}


def _get_node_kernel():
    """The compiled CUDA extension, loaded on first use (in-place, prebuilt .so, JIT build or
    setuptools build)."""
    global _NODE_KERNEL
    global _NODE_KERNEL_IMPORT_ERROR

    if _NODE_KERNEL is not None:
        return _NODE_KERNEL

    if _NODE_KERNEL_IMPORT_ERROR is not None:
        raise ImportError(_IMPORT_HINT + "\n" + _NODE_KERNEL_IMPORT_ERROR.args[0]) from _NODE_KERNEL_IMPORT_ERROR

    choice = os.environ.get("WARPGBM_KERNEL_SOURCE", "auto").strip().lower()
    if choice not in _SOURCE_CHOICES:
        raise ValueError(f"WARPGBM_KERNEL_SOURCE must be one of {_SOURCE_CHOICES}, got '{choice}'")
    order = ["inplace", "prebuilt", "jit", "build"] if choice == "auto" else [choice]

    attempts = []
    for name in order:
        try:
            module, path = _LOADERS[name]()
        except Exception as e:  # noqa: BLE001 - record every failure reason
            attempts.append(f"{name}: {type(e).__name__}: {e}")
            continue
        _NODE_KERNEL = module
        _KERNEL_INFO.update(source=name, path=path or getattr(module, "__file__", None), attempts=attempts)
        try:
            _KERNEL_INFO["tag"] = kernel_tag()
        except Exception:  # noqa: BLE001
            pass
        return _NODE_KERNEL

    err = ImportError("Attempts:\n  " + "\n  ".join(attempts))
    _NODE_KERNEL_IMPORT_ERROR = err
    _KERNEL_INFO["attempts"] = attempts
    raise ImportError(_IMPORT_HINT + "\n" + err.args[0]) from err


def kernel_info():
    """Reports which path provided the kernel (loading it if needed): a dict with source
    ('inplace' | 'prebuilt' | 'jit' | 'build'), path, tag and the failed earlier attempts."""
    _get_node_kernel()
    return dict(_KERNEL_INFO)
