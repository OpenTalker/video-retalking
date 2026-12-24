"""Job-local scratch files shared by the CLI, Cog and segmented UI."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def job_directory(parent):
    root = Path("temp") / parent
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="job-", dir=root) as directory:
        yield Path(directory)
