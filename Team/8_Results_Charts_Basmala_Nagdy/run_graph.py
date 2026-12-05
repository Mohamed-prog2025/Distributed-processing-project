
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent / "0_Execution_Engine_Judy"
GRAPH = HERE.parent / "5_Graph_BFS_Degree_Mariam"


def main():
    with tempfile.TemporaryDirectory() as temp:
        build = Path(temp)
        shutil.copytree(ENGINE / "engine", build / "engine")
        algorithms = build / "algorithms"
        algorithms.mkdir()
        (algorithms / "__init__.py").touch()
        shutil.copy(ENGINE / "base.py", algorithms)
        for name in ("graph.py", "bfs.py", "degree_centrality.py"):
            shutil.copy(GRAPH / name, algorithms)
        shutil.copy(HERE / "graph_experiments.py", build)

        command = [sys.executable, "graph_experiments.py",
                   str(HERE / "results_graph"), *sys.argv[1:]]
        sys.exit(subprocess.run(command, cwd=build).returncode)


if __name__ == "__main__":
    main()
