"""Basic smoke tests for the product_search package."""


def test_package_import() -> None:
    import importlib

    module = importlib.import_module("product_search")
    assert hasattr(module, "OptimizedInteractiveProductSearch")
