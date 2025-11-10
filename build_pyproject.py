from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import jinja2
import polars as pl
from packaging.version import InvalidVersion, Version

COMPAT_DF_CSV = Path(__file__).parent / "tf_torch_compat.csv"
PYPROJECT_JINJA = Path(__file__).parent / "pyproject.j2"
MIN_TF = Version("2.10")
MAX_TF = Version("2.20")
TORCH_VERSIONS = tuple(Version(v) for v in ("2.0.1", "2.3.1", "2.5.1", "2.7.1"))


class IncompatibleError(ValueError): ...


@lru_cache
def read_compat_df() -> pl.DataFrame:
    return pl.read_csv(
        COMPAT_DF_CSV,
        schema={
            "ERROR": pl.String,
            "PYTHON": pl.String,
            "TORCH": pl.String,
            "TENSORFLOW": pl.String,
            "LD_LIBRARY_PATH": pl.Boolean,
            "CUDNN": pl.String,
        },
    )


def create_deps(torch: str, tf: str) -> str:
    try:
        torchv, tfv = Version(torch), Version(tf)
    except InvalidVersion as e:
        raise ValueError("TORCH and TF must be valid versions") from e
    if torchv not in TORCH_VERSIONS:
        raise NotImplementedError(f"Only PyTorch versions: {TORCH_VERSIONS} tested")
    if not MIN_TF <= tfv <= MAX_TF:
        raise NotImplementedError(f"Only TensorFlow versions between {MIN_TF} and {MAX_TF} tested")

    tfv = Version(f"{tfv.major}.{tfv.minor}.0")

    py_df = read_compat_df().drop("PYTHON").unique()
    just_torch_df = py_df.filter(pl.col("TORCH") == str(torchv))
    just_tf_df = py_df.filter(pl.col("TENSORFLOW") == str(tfv))
    too_recent: list[str] = []
    if len(just_torch_df) == 1 and just_torch_df["ERROR"].item() == "PYTHON_TOO_RECENT":
        too_recent.append("PyTorch")
    if len(just_tf_df) == 1 and just_tf_df["ERROR"].item() == "PYTHON_TOO_RECENT":
        too_recent.append("TensorFlow")
    if too_recent:
        raise IncompatibleError(f"Python version too recent for: {', '.join(too_recent)}")
    combined = just_torch_df.filter(pl.col("TENSORFLOW") == str(tfv))
    if len(combined) != 1:
        print(combined) # noqa: T201
        raise RuntimeError("previous checks failed")
    if error := combined["ERROR"].item():
        raise IncompatibleError(error)

    ld_lib: bool | None = combined["LD_LIBRARY_PATH"].item()
    if ld_lib is None or ld_lib == tfv < Version("2.14.0"):
        raise RuntimeError("previous checks failed")
    deps = f'["torch=={torchv}", "tensorflow~={tfv}"'
    if tfv >= Version("2.13.0"):
        deps += ", 'tensorflow-metal; platform_system == \"Darwin\"'"

    additional_deps: str | None = combined["CUDNN"].item()
    if additional_deps:
        for d in additional_deps.split():
            if d.startswith("numpy"):
                deps += f', "{d}"'
            else:
                deps += f', \'{d}; platform_system == "Linux" and platform_machine == "x86_64"\''
    deps += "]"

    extra_name = f"v{tfv.major}{tfv.minor}v{torchv.major}{torchv.minor}{torchv.micro}"
    return f"{extra_name} = {deps}"


if __name__ == "__main__":
    all_deps: list[str] = []
    for minor in range(MIN_TF.minor, MAX_TF.minor + 1):
        for torch in TORCH_VERSIONS:
            try:
                all_deps.append(create_deps(str(torch), f"2.{minor}.0"))
            except IncompatibleError:  # noqa: PERF203
                continue

    template = jinja2.Template(PYPROJECT_JINJA.read_text())
    full_pyproject = template.render(deps="\n".join(all_deps))
    Path("pyproject.toml").write_text(full_pyproject)
