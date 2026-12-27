"""Fail early when the CUDA toolkit used to build DAIN extensions is incomplete."""
from __future__ import print_function

import os
import shutil
import subprocess
import sys
import tempfile


def _version_tuple(text):
    parts = []
    for token in str(text).split('.'):
        digits = ''
        for char in token:
            if char.isdigit():
                digits += char
            else:
                break
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def _max_supported_gcc(cuda_version):
    """Highest GCC major release documented for common CUDA toolkit versions."""
    version = _version_tuple(cuda_version)
    if not version:
        return None
    if version >= (12, 4):
        return 13
    if version >= (12, 0):
        return 12
    if version >= (11, 5):
        return 11
    if version >= (11, 1):
        return 10
    if version >= (11, 0):
        return 9
    if version >= (10, 1):
        return 8
    if version >= (10, 0):
        return 7
    if version >= (9, 0):
        return 6
    return None


def _cuda_home():
    env_home = os.environ.get('CUDA_HOME') or os.environ.get('CUDA_PATH')
    try:
        from torch.utils.cpp_extension import CUDA_HOME
    except Exception:
        CUDA_HOME = None
    return CUDA_HOME or env_home


def _header_roots(cuda_home):
    roots = []
    if not cuda_home:
        return roots
    roots.append(os.path.join(cuda_home, 'include'))
    targets = os.path.join(cuda_home, 'targets')
    if os.path.isdir(targets):
        for name in sorted(os.listdir(targets)):
            roots.append(os.path.join(targets, name, 'include'))
    return roots


def _find_header(roots, relative_path):
    for root in roots:
        path = os.path.join(root, relative_path)
        if os.path.isfile(path):
            return path
    return None


def _host_compiler():
    return (
        os.environ.get('CUDAHOSTCXX')
        or os.environ.get('CXX')
        or os.environ.get('CC')
        or shutil.which('c++')
        or shutil.which('g++')
        or shutil.which('gcc')
    )


def _gcc_major():
    compiler = _host_compiler()
    if not compiler:
        return None, None
    output = ''
    for args in ([compiler, '-dumpfullversion'], [compiler, '-dumpversion']):
        try:
            output = subprocess.check_output(
                args,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
            ).strip()
            if output:
                break
        except Exception:
            continue
    if not output:
        return compiler, None
    version = _version_tuple(output.split()[0] if output else '')
    return compiler, (version[0] if version else None)


def _nvcc_path(cuda_home):
    if cuda_home:
        candidate = os.path.join(cuda_home, 'bin', 'nvcc')
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return shutil.which('nvcc')


def _probe_nvcc(nvcc):
    source_path = None
    output_path = None
    try:
        source = tempfile.NamedTemporaryFile('w', suffix='.cu', delete=False)
        source_path = source.name
        source.write('#include <cuda_runtime.h>\nint dain_cuda_probe;\n')
        source.close()
        output = tempfile.NamedTemporaryFile('wb', suffix='.o', delete=False)
        output_path = output.name
        output.close()
        command = [nvcc, '-c', source_path, '-o', output_path]
        host_compiler = os.environ.get('CUDAHOSTCXX') or os.environ.get('CXX')
        if host_compiler:
            command[1:1] = ['-ccbin', host_compiler]
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
        )
        return result.returncode == 0, result.stdout
    except Exception as exc:
        return False, str(exc)
    finally:
        for path in (source_path, output_path):
            if path and os.path.exists(path):
                os.remove(path)


def _torch_include_roots():
    import torch
    roots = []
    try:
        from torch.utils.cpp_extension import include_paths
        try:
            roots.extend(include_paths(cuda=True))
        except TypeError:
            roots.extend(include_paths(True))
    except Exception:
        pass
    torch_dir = os.path.dirname(torch.__file__)
    roots.extend([
        os.path.join(torch_dir, 'include'),
        os.path.join(torch_dir, 'lib', 'include'),
    ])
    unique = []
    seen = set()
    for root in roots:
        if root and root not in seen:
            seen.add(root)
            unique.append(root)
    return unique


def _read_text(path):
    with open(path, 'r', errors='replace') as handle:
        return handle.read()


def _torch_cuda_headers():
    roots = _torch_include_roots()
    context = _find_header(roots, os.path.join('ATen', 'cuda', 'CUDAContext.h'))
    macros_header = _find_header(roots, os.path.join('c10', 'cuda', 'CUDAMacros.h'))
    generated = _find_header(roots, os.path.join('c10', 'cuda', 'impl', 'cuda_cmake_macros.h'))
    needs_generated = False
    for path in (context, macros_header):
        if path and 'cuda_cmake_macros.h' in _read_text(path):
            needs_generated = True
            break
    return roots, context, generated, needs_generated


def _print_incomplete_headers(runtime_header):
    print('The CUDA toolkit headers used by nvcc are incomplete.', file=sys.stderr)
    if runtime_header:
        print('Found {} but not crt/host_defines.h.'.format(runtime_header), file=sys.stderr)
    print(
        'CUDA 10.1 and later expect $CUDA_HOME/include/crt/host_defines.h. '
        'Reinstall the CUDA development headers for this toolkit. '
        'Copying host_defines.h into a new crt/ directory makes the include recurse '
        'and does not fix the build.',
        file=sys.stderr,
    )


def main():
    try:
        import torch
    except Exception as exc:
        print('Need pytorch>=1.0.0 in the current Python environment: {}'.format(exc), file=sys.stderr)
        return 1

    cuda_home = _cuda_home()
    nvcc = _nvcc_path(cuda_home)
    print('PyTorch {}  CUDA {}  CUDA_HOME {}'.format(
        torch.__version__,
        getattr(torch.version, 'cuda', None),
        cuda_home or '(not found)',
    ))

    if not nvcc:
        print(
            'nvcc was not found. Install a CUDA toolkit that matches '
            'torch.version.cuda and set CUDA_HOME to that toolkit, for example '
            'export CUDA_HOME=/usr/local/cuda.',
            file=sys.stderr,
        )
        return 1
    print('nvcc {}'.format(nvcc))

    roots = _header_roots(cuda_home)
    host_defines = _find_header(roots, os.path.join('crt', 'host_defines.h'))
    runtime_header = _find_header(roots, 'cuda_runtime_api.h')
    runtime_needs_crt = False
    if runtime_header:
        runtime_needs_crt = 'crt/host_defines.h' in _read_text(runtime_header)
    if host_defines:
        print('CUDA headers {}'.format(os.path.dirname(os.path.dirname(host_defines))))
    elif runtime_needs_crt:
        _print_incomplete_headers(runtime_header)
        return 1
    else:
        ok, output = _probe_nvcc(nvcc)
        if not ok:
            if output and 'host_defines.h' in output:
                _print_incomplete_headers(runtime_header)
            else:
                print('nvcc could not compile a CUDA runtime probe.', file=sys.stderr)
            if output:
                print(output.strip(), file=sys.stderr)
            return 1
        print('nvcc can compile a CUDA runtime probe')

    include_roots, context, generated, needs_generated = _torch_cuda_headers()
    missing = []
    if not context:
        missing.append('ATen/cuda/CUDAContext.h')
    if needs_generated and not generated:
        missing.append('c10/cuda/impl/cuda_cmake_macros.h')
    if missing:
        print(
            'The installed PyTorch package is missing CUDA C++ headers: {}.'.format(
                ', '.join(missing)
            ),
            file=sys.stderr,
        )
        print(
            'Looked under: {}.'.format(', '.join(include_roots) if include_roots else '(none)'),
            file=sys.stderr,
        )
        print(
            'Reinstall PyTorch in this same Python environment. A system copy of c10 under '
            '/usr/include cannot replace the headers shipped with the torch package.',
            file=sys.stderr,
        )
        return 1

    compiler, gcc_major = _gcc_major()
    max_gcc = _max_supported_gcc(getattr(torch.version, 'cuda', None))
    if compiler and gcc_major and max_gcc and gcc_major > max_gcc:
        print(
            'Warning: {} reports GCC {}. CUDA {} is documented for GCC {} or older. '
            'Use an older compiler if nvcc rejects this one.'.format(
                compiler, gcc_major, torch.version.cuda, max_gcc
            ),
            file=sys.stderr,
        )
    return 0


if __name__ == '__main__':
    sys.exit(main())
