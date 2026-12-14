import pytest


@pytest.fixture(autouse=True, scope="module")
def _shutdown_ray_after_module():
    """Stop any Ray instance a module's solver started."""
    import ray

    yield
    ray.shutdown()
