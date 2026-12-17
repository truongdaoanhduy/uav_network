"""Build an isolated Linux x86_64 Warp 1.20.1 CPU package without forced F16C.

Use a project Python that already has requirements installed. Its dependencies
are shared read-only; Warp and its kernel cache live only in --output.
System prerequisites: git and GCC/G++ 13 (tested on Ubuntu 24.04).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

COMMIT = '74026ae841bef9dd2d33328078cd34da60c8ec2a'
HERE = Path(__file__).resolve().parent


def run(args, *, cwd=None, env=None):
    print('Running:', ' '.join(map(str, args)), flush=True)
    subprocess.run(list(map(str, args)), cwd=cwd, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--python', default=sys.executable, type=Path)
    args = parser.parse_args()
    if platform.system() != 'Linux' or platform.machine() != 'x86_64':
        parser.error('This patch/build is verified only for Linux x86_64')
    for command in ('git', 'g++', 'strip'):
        if not shutil.which(command):
            parser.error('Missing system tool: ' + command)
    output = args.output.resolve()
    if output.exists():
        parser.error('--output must be new; existing environments are preserved')
    base_python = args.python.absolute()
    purelib = subprocess.check_output([str(base_python), '-c',
        'import sysconfig; print(sysconfig.get_path("purelib"))'], text=True).strip()
    output.mkdir(parents=True)
    source = output / 'source'
    env = os.environ.copy()
    env.update(WARP_CACHE_PATH=str(output/'kernel_cache'), OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    run(['git', 'clone', '--depth', '1', '--branch', 'v1.20.1',
         'https://github.com/NVIDIA/warp.git', source])
    actual = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != COMMIT:
        raise RuntimeError('Upstream tag changed; refusing an unreviewed source revision')
    patch = HERE / 'warp1201_noavx.patch'
    run(['git', 'apply', '--check', patch], cwd=source)
    run(['git', 'apply', patch], cwd=source)
    run([base_python, '-m', 'venv', '--system-site-packages', output/'venv'])
    python = output/'venv/bin/python'
    site = Path(subprocess.check_output([str(python), '-c',
        'import sysconfig; print(sysconfig.get_path("purelib"))'], text=True).strip())
    (site/'v421_base_dependencies.pth').write_text(purelib+'\n')
    # Set the cache before build_lib imports Warp and clears compiled objects.
    (site/'v421_warp_cache.pth').write_text(
        'import os; os.environ.setdefault("WARP_CACHE_PATH", '+repr(env['WARP_CACHE_PATH'])+')\n')
    run([python, '-m', 'pip', 'install', '--no-deps', '--ignore-installed',
         '-r', HERE/'requirements.txt'], cwd=output, env=env)
    run([python, 'build_lib.py', '--no-cuda', '--no-use-libmathdx', '-j', '1'], cwd=source, env=env)
    # Distribution metadata makes the local build distinguishable from NVIDIA's
    # wheel; the native API/core version remains exactly 1.20.1.
    (source/'VERSION.md').write_text('1.20.1+v421.noavx\n')
    # A local Ubuntu build is not certified manylinux: upstream's default tag
    # would overstate compatibility with older glibc versions.
    run([python, '-m', 'pip', 'wheel', '--no-deps', '--no-build-isolation',
         '--config-settings=--build-option=--manylinux=linux',
         '--wheel-dir', output/'dist', source], cwd=output, env=env)
    wheels = list((output/'dist').glob('*.whl'))
    if len(wheels) != 1:
        raise RuntimeError('Expected exactly one CPU wheel')
    run([python, '-m', 'pip', 'install', '--no-deps', '--ignore-installed', wheels[0]], cwd=output, env=env)
    run([python, HERE/'verify.py'], cwd=output, env=env)
    manifest = dict(schema='V421_WARP_CPU_NOAVX_BUILD_1', upstream_commit=COMMIT,
        patch_sha256=hashlib.sha256(patch.read_bytes()).hexdigest(),
        wheel=wheels[0].name, wheel_sha256=hashlib.sha256(wheels[0].read_bytes()).hexdigest(),
        python=str(python), base_dependency_path=purelib, cpu_only=True,
        kernel_cache=env['WARP_CACHE_PATH'], build_libc=platform.libc_ver(),
        platform_scope='Local Linux build; rebuild on other distributions')
    (output/'BUILD_MANIFEST.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == '__main__':
    main()
