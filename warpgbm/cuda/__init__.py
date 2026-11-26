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
    "warpgbm/cuda/prebuilt/<tag>/, or make nvcc + ninja available for a JIT build."
)

_SOURCE_CHOICES = ("auto", "inplace", "prebuilt", "jit")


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


def _try_jit():
    import shutil

    import torch
    from torch.utils import cpp_extension

    if cpp_extension.CUDA_HOME is None:
        raise ImportError("nvcc not found (torch.utils.cpp_extension.CUDA_HOME is None)")
    if shutil.which("ninja") is None:
        # the pip 'ninja' package may only provide the binary next to the interpreter
        bindir = os.path.dirname(sys.executable)
        if os.path.exists(os.path.join(bindir, "ninja")):
            os.environ["PATH"] = bindir + os.pathsep + os.environ.get("PATH", "")
        else:
            raise ImportError("ninja not found on PATH")
    if not os.environ.get("TORCH_CUDA_ARCH_LIST") and torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    build_dir = _build_dir(kernel_tag())
    module = cpp_extension.load(
        name=_EXT_NAME,
        sources=[os.path.join(_HERE, s) for s in _SOURCES],
        build_directory=build_dir,
        verbose=os.environ.get("WARPGBM_VERBOSE_BUILD", "0") == "1",
    )
    return module, os.path.join(build_dir, f"{_EXT_NAME}.so")


_LOADERS = {"inplace": _try_inplace, "prebuilt": _try_prebuilt, "jit": _try_jit}


def _get_node_kernel():
    """The compiled CUDA extension, loaded on first use (in-place, prebuilt .so, or JIT build)."""
    global _NODE_KERNEL
    global _NODE_KERNEL_IMPORT_ERROR

    if _NODE_KERNEL is not None:
        return _NODE_KERNEL

    if _NODE_KERNEL_IMPORT_ERROR is not None:
        raise ImportError(_IMPORT_HINT + "\n" + _NODE_KERNEL_IMPORT_ERROR.args[0]) from _NODE_KERNEL_IMPORT_ERROR

    choice = os.environ.get("WARPGBM_KERNEL_SOURCE", "auto").strip().lower()
    if choice not in _SOURCE_CHOICES:
        raise ValueError(f"WARPGBM_KERNEL_SOURCE must be one of {_SOURCE_CHOICES}, got '{choice}'")
    order = ["inplace", "prebuilt", "jit"] if choice == "auto" else [choice]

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
    ('inplace' | 'prebuilt' | 'jit'), path, tag and the failed earlier attempts."""
    _get_node_kernel()
    return dict(_KERNEL_INFO)
