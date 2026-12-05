import os
import subprocess
import sys


def test_fresh_data_dir_gets_output_folders(tmp_path):
    """Importing the package against an empty NFLML_DATA_DIR must create the folders result files are written to."""
    env = {**os.environ, "NFLML_DATA_DIR": str(tmp_path / "fresh")}
    subprocess.run([sys.executable, "-c", "import nflml.config"], env=env, check=True)
    assert {"runs", "predictions", "reports", "prospects"} <= {p.name for p in (tmp_path / "fresh").iterdir()}
