import os
import tempfile
from pathlib import Path


os.environ["RAGLAB_ENV_FILE"] = str(
    Path(tempfile.gettempdir()) / f"raglab-tests-{os.getpid()}-missing.env"
)