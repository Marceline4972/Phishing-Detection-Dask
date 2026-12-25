from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phishing.config import load_config
from phishing.data import dask_client


@pytest.fixture(scope="session")
def dask_test_client():
    """Share a single LocalCluster across all tests to avoid Windows respawn hangs."""
    cfg = load_config()
    with dask_client(
        cfg,
        n_workers=2,
        threads_per_worker=1,
        memory_limit="1GB",
        dashboard_address=None,
    ) as client:
        yield client
