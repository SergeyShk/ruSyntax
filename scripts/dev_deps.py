"""
Колеса dev-версий зависимостей с TestPyPI для проверки колес пакета

Описание:
    Зависимость в dev-версии, до выпуска поставщика, есть только на TestPyPI. Ее колесо
    для текущего интерпретатора, без зависимостей, кладется в каталог для --find-links;
    остальные зависимости ставятся с PyPI. Без dev-версий в pyproject.toml каталог пуст

Использование:
    python scripts/dev_deps.py КАТАЛОГ
"""

import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    dest = Path(sys.argv[1])
    dest.mkdir(parents=True, exist_ok=True)
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    for spec in project["dependencies"]:
        if re.search(r"\.dev\d", spec):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "download",
                    "--quiet",
                    "--no-deps",
                    "--only-binary",
                    ":all:",
                    "--dest",
                    str(dest),
                    "--index-url",
                    "https://test.pypi.org/simple/",
                    spec,
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
