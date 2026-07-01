def test_import_package():
    import cmap2d as c2d

    assert hasattr(c2d, "get_2d_cmap")
    assert hasattr(c2d, "Cmap2D")


def test_all_public_names_are_importable():
    import cmap2d as c2d

    for name in c2d.__all__:
        assert hasattr(c2d, name)


def test_removed_internal_modules_are_not_importable():
    import importlib.util

    for module_name in [
        "cmap2d.base",
        "cmap2d.cbar_2d",
        "cmap2d.cmaps_2d",
        "cmap2d.cmy",
        "cmap2d.rgb",
        "cmap2d.rgb_cmy",
        "cmap2d.two_colors",
    ]:
        assert importlib.util.find_spec(module_name) is None
