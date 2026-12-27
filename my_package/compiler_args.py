import os


# References: https://developer.nvidia.com/cuda-gpus
_CANDIDATE_ARCHES = [
    '37',  # Tesla K80
    '50', '52',  # Maxwell
    '60', '61',  # Pascal
    '70',  # Volta
    '75',  # Turing
    '80', '86',  # Ampere
    '89',  # Ada
    '90',  # Hopper
]
_FALLBACK_ARCHES = ['37', '50', '52', '60', '61', '70', '75']


def _torch_version():
    try:
        import torch
        parts = torch.__version__.split('+')[0].split('.')
        return int(parts[0]), int(parts[1])
    except Exception:
        return 1, 0


def _aten_header_paths():
    paths = []
    try:
        import os
        import torch
        torch_dir = os.path.dirname(torch.__file__)
        paths.extend([
            os.path.join(torch_dir, 'include', 'ATen', 'ATen.h'),
            os.path.join(torch_dir, 'lib', 'include', 'ATen', 'ATen.h'),
        ])
        try:
            from torch.utils.cpp_extension import include_paths
            try:
                include_dirs = include_paths(cuda=True)
            except TypeError:
                include_dirs = include_paths(True)
            for include_dir in include_dirs:
                paths.append(os.path.join(include_dir, 'ATen', 'ATen.h'))
        except Exception:
            pass
    except Exception:
        return []
    unique = []
    seen = set()
    for path in paths:
        if path not in seen:
            seen.add(path)
            unique.append(path)
    return unique


def _aten_required_std():
    """Read the C++ dialect enforced by the installed ATen headers."""
    try:
        import os
        for path in _aten_header_paths():
            if not os.path.isfile(path):
                continue
            with open(path, 'r') as handle:
                text = handle.read()
            if 'C++20 or later' in text:
                return 'c++20'
            if 'C++17 or later' in text:
                return 'c++17'
            if 'C++14 or later' in text:
                return 'c++14'
    except Exception:
        return None
    return None


def _cxx_std():
    """Match the C++ standard required by the installed PyTorch headers."""
    required = _aten_required_std()
    if required:
        return required
    major, minor = _torch_version()
    if (major, minor) >= (2, 14):
        return 'c++20'
    if (major, minor) >= (2, 1):
        return 'c++17'
    if (major, minor) >= (1, 5):
        return 'c++14'
    return 'c++11'


def _nvcc_path():
    try:
        import os
        cuda_home = os.environ.get('CUDA_HOME') or os.environ.get('CUDA_PATH')
        if cuda_home:
            candidate = os.path.join(cuda_home, 'bin', 'nvcc')
            if os.path.exists(candidate):
                return candidate
    except Exception:
        pass
    return 'nvcc'


def _nvcc_supported_arches():
    try:
        import subprocess
        output = subprocess.check_output(
            [_nvcc_path(), '--list-gpu-code'],
            stderr=subprocess.STDOUT,
            universal_newlines=True,
        )
        supported = set()
        for line in output.splitlines():
            token = line.strip()
            if token.startswith('sm_'):
                supported.add(token[3:])
        return supported
    except Exception:
        # CUDA 9 predates --list-gpu-code and does not support Turing or newer.
        try:
            version = subprocess.check_output(
                [_nvcc_path(), '--version'], universal_newlines=True
            )
            if 'release 9.' in version:
                return set(_FALLBACK_ARCHES) - {'75'}
        except Exception:
            pass
        return None


def _gencode_args():
    supported = _nvcc_supported_arches()
    arches = []
    candidates = _CANDIDATE_ARCHES if supported is not None else _FALLBACK_ARCHES
    for arch in candidates:
        if supported is None or arch in supported:
            arches.append(arch)
    try:
        import torch
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            local = '{}{}'.format(major, minor)
            if local not in arches and (supported is None or local in supported):
                arches.append(local)
    except Exception:
        pass
    args = []
    for arch in arches:
        args.extend(['-gencode', 'arch=compute_{0},code=sm_{0}'.format(arch)])
    args.append('-w')
    return args


def nvcc_host_compiler_args():
    """Use the same explicit CUDA host compiler in the build and preflight."""
    compiler = os.environ.get('CC')
    return ['-ccbin', compiler] if compiler and os.name != 'nt' else []


_cxx_standard = _cxx_std()
nvcc_args = nvcc_host_compiler_args() + _gencode_args()
if _torch_version() == (1, 0):
    nvcc_args.append('-DDAIN_LEGACY_ATEN')
# CUDA kernels include ATen/ATen.h, so nvcc needs the same dialect as the host
# compiler when PyTorch 2.14+ requires C++20. Older nvcc builds keep the
# previous flag list and rely on the host compiler default.
if _cxx_standard == 'c++20':
    nvcc_args = ['-std=c++20'] + nvcc_args
cxx_args = ['-std={}'.format(_cxx_standard), '-w']
