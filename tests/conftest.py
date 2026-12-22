import pytest

from tests.fixtures.synth import make_synth_manifest


@pytest.fixture(scope="session")
def synth_root(tmp_path_factory):
    """A temp project folder with data/manifests/synth.parquet and its clips (120 examples, 6 speakers)."""
    root = tmp_path_factory.mktemp("proj")
    make_synth_manifest(root, n=120, seed=0)
    return root
