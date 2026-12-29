import os
import subprocess
from pathlib import Path

from models.paths import NATIVE


def build():
    suffix, flag = (".dll", "-static") if os.name == "nt" else (".so", "-fPIC")
    for unit in ("sweep", "costs"):
        source = Path(__file__).with_name(unit + ".cpp")
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-shared",
                flag,
                str(source),
                "-o",
                str(NATIVE / (unit + suffix)),
            ],
            check=True,
        )


if __name__ == "__main__":
    build()
