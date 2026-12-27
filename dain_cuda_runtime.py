"""Runtime checks for DAIN custom layers."""


def require_cuda_kernels(tensor, op_name):
    if not tensor.is_cuda:
        raise RuntimeError(
            "{0} only ships CUDA kernels in this repository. "
            "The *_cpu_forward / *_cpu_backward symbols are not implemented. "
            "Move the model and inputs to GPU.".format(op_name)
        )
