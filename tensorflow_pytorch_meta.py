from __future__ import annotations

import sys
import sysconfig
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

__version__ = "0.1.0"


def activate_tf() -> None:
    """Print shell command to set up TensorRT/NVIDIA library paths for the current shell.

    - If TensorFlow < 2.14 (or not installed), sets LD_LIBRARY_PATH to include
      NVIDIA and TensorRT library directories.
    - If TensorFlow >= 2.14, LD_LIBRARY_PATH is left unchanged.
    """
    python_site = Path(sysconfig.get_paths()["purelib"])

    # Detect TensorFlow version without importing
    try:
        tf_version_str = version("tensorflow")
        tf_version_str_splits = tf_version_str.split(".")
        tf_version = (int(tf_version_str_splits[0]), int(tf_version_str_splits[1]))
    except PackageNotFoundError:
        tf_version = (0, 0)  # Not installed

    if tf_version >= (2, 14):
        print("TensorFlow >= 2.14 detected, LD_LIBRARY_PATH unchanged", file=sys.stderr)  # noqa: T201
        return

    # Collect relevant library directories
    lib_dirs: list[Path] = []
    # NVIDIA libraries: match site-packages/nvidia/*/lib
    lib_dirs.extend(lib for lib in python_site.glob("nvidia/*/lib") if lib.is_dir())

    # TensorRT packages: match site-packages/tensorrt*
    lib_dirs.extend(lib for lib in python_site.glob("tensorrt*") if lib.is_dir())

    # Join dirs with ':' like in LD_LIBRARY_PATH
    ld_paths = ":".join(str(lib) for lib in lib_dirs)

    # Print shell command for eval
    print("Run the command to update LD_LIBRARY_PATH or use eval $(activate-tf):", file=sys.stderr)  # noqa: T201
    print(f'export LD_LIBRARY_PATH="{ld_paths}${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"')  # noqa: T201


if __name__ == "__main__":
    activate_tf()
