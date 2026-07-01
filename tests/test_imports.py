def test_import_package():
    import cmap2d as c2d

    assert hasattr(c2d, "get_2d_cmap")
    assert hasattr(c2d, "Cmap2D")
