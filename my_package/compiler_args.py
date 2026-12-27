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


def _cxx_std():
    """Match the C++ standard required by the installed PyTorch headers."""
    major, minor = _torch_version()
    if (major, minor) >= (2, 1):
        return 'c++17'
    if (major, minor) >= (1, 5):
        return 'c++14'
    return 'c++11'


def _nvcc_supported_arches():
    try:
        import os
        import subprocess
        nvcc = 'nvcc'
        cuda_home = os.environ.get('CUDA_HOME') or os.environ.get('CUDA_PATH')
        if cuda_home:
            candidate = os.path.join(cuda_home, 'bin', 'nvcc')
            if os.path.exists(candidate):
                nvcc = candidate
        output = subprocess.check_output(
            [nvcc, '--list-gpu-code'],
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


nvcc_args = _gencode_args()
cxx_args = ['-std={}'.format(_cxx_std()), '-w']
