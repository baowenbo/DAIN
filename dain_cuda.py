"""Import helpers that explain how to build missing DAIN CUDA extensions."""

DAIN_BUILD_HINT = (
    "Build the DAIN CUDA extensions first:\n"
    "  cd my_package && ./build.sh"
)
CORRELATION_BUILD_HINT = (
    "Build the PWC-Net correlation extension first:\n"
    "  cd PWCNet/correlation_package_pytorch1_0 && ./build.sh"
)


def import_cuda_extension(module_name, hint):
    try:
        return __import__(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == module_name:
            raise ModuleNotFoundError(
                "No module named '{0}'. {1}".format(module_name, hint)
            ) from exc
        raise
