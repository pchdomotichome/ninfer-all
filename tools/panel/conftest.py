import pytest


@pytest.fixture
def fails():
    """Los tests de f0 acumulan sus fallos acá; el teardown los reporta."""
    out: list[str] = []
    yield out
    assert not out, "fallos: " + "; ".join(out)
