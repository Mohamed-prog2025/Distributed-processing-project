
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent / "0_Execution_Engine_Judy"
KMEANS = HERE.parent / "7_KMeans_Janna"


def main():
    with tempfile.TemporaryDirectory() as temp:
        build = Path(temp)
        
        shutil.copytree(ENGINE / "engine", build / "engine")
        shutil.copy(ENGINE / "run_experiments.py", build)
        algorithms = build / "algorithms"
        algorithms.mkdir()
        (algorithms / "__init__.py").touch()
        for name in ("base.py", "demo_algorithms.py"):
            shutil.copy(ENGINE / name, algorithms)
        for name in ("kmeans.py", "kmeans_data.py", "kmeans_viz.py"):
            shutil.copy(KMEANS / name, algorithms)
        shutil.copy(KMEANS / "run_kmeans_experiments.py", build)

        command = [sys.executable, "run_kmeans_experiments.py",
                   "--out", str(HERE / "results_kmeans"), *sys.argv[1:]]
        sys.exit(subprocess.run(command, cwd=build).returncode)


if __name__ == "__main__":
    main()
