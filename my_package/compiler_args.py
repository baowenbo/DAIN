# References: https://developer.nvidia.com/cuda-gpus
nvcc_args = [
    # Tesla: K80, K80
    '-gencode', 'arch=compute_37,code=sm_37',

    # Maxwell
    '-gencode', 'arch=compute_50,code=sm_50',
    '-gencode', 'arch=compute_52,code=sm_52',

    # Pascal
    '-gencode', 'arch=compute_60,code=sm_60',
    '-gencode', 'arch=compute_61,code=sm_61',

    # Volta
    '-gencode', 'arch=compute_70,code=sm_70',

    # Turing
    '-gencode', 'arch=compute_75,code=sm_75',

    '-w'  # Ignore compiler warnings.
]


def _append_local_gpu_arch(args):
    """Add the current GPU arch so newer cards can compile even if unlisted."""
    try:
        import torch
        if not torch.cuda.is_available():
            return
        major, minor = torch.cuda.get_device_capability(0)
        arch = '{}{}'.format(major, minor)
        flag = 'arch=compute_{},code=sm_{}'.format(arch, arch)
        if flag not in args:
            args.extend(['-gencode', flag])
    except Exception:
        return


_append_local_gpu_arch(nvcc_args)

cxx_args = ['-std=c++11', '-w']
