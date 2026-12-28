"""Minimal setup.py to force platform-specific, Python-independent wheel tags.

setuptools does not detect bundled native shared libraries (.so/.dylib/.dll)
as binary extensions by default — it treats them as data files and produces
a `py3-none-any` wheel, which is wrong because the shared library is
platform-specific. Overriding `has_ext_modules()` forces the platform tag, but
also a `cp312-cp312` one, although cffi's ABI mode works on every Python 3:
`get_tag()` restores `py3-none` (e.g. `py3-none-manylinux_2_28_x86_64`).
Renaming the file afterwards is not enough: the tag is also written in the
wheel's metadata, which `uv pip check` reads.
"""

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.dist import Distribution


class BinaryDistribution(Distribution):
    def has_ext_modules(self) -> bool:
        return True


class PlatformWheel(bdist_wheel):
    def get_tag(self) -> tuple[str, str, str]:
        python, abi, platform = super().get_tag()
        # Android wheels stay tied to the one CPython cibuildwheel builds for.
        if platform.startswith("android"):
            return python, abi, platform
        return "py3", "none", platform


setup(
    distclass=BinaryDistribution,
    cmdclass={"bdist_wheel": PlatformWheel},
    packages=["libembedding"],
    package_dir={"": "src"},
)
