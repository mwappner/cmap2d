from importlib.resources import files

import matplotlib.image as mpimg

import cmap2d as c2d

SELECTED_NAME = "teuling_fig2"


def test_curated_external_metadata_loads():
    info = c2d.cmap_info(SELECTED_NAME)

    assert info.display_name == "Teuling et al. Fig. 2"
    assert info.source == "ColorMap Explorer"
    assert info.license == "Apache-2.0"
    assert info.reference


def test_cmap_info_accepts_named_colormap_objects():
    analytic_info = c2d.cmap_info(c2d.cm.RG)
    sampled_info = c2d.cmap_info(c2d.cm.constant_blue)

    assert analytic_info.name == "RG"
    assert analytic_info.category == "RGB"
    assert sampled_info.name == "constant_blue"
    assert sampled_info.source == "ColorMap Explorer"


def test_curated_external_png_exists_as_package_data():
    info = c2d.cmap_info(SELECTED_NAME)
    image = files("cmap2d.external_data.colormap_explorer").joinpath(info.image)

    assert image.is_file()


def test_curated_external_get_2d_cmap_returns_callable_cmap2d():
    cmap = c2d.get_2d_cmap(SELECTED_NAME)

    assert callable(cmap)
    assert isinstance(cmap, c2d.Cmap2D)
    assert cmap(0, 0).shape[-1] in (3, 4)


def test_curated_external_cm_namespace_access_works():
    cmap = c2d.cm.teuling_fig2

    assert callable(cmap)
    assert "teuling_fig2" in dir(c2d.cm)


def test_registry_filters_by_category_and_kind():
    assert "RG" in c2d.list_2d_cmaps(category="RGB")
    assert "CM" in c2d.list_2d_cmaps(category="CMY")
    assert "RC" in c2d.list_2d_cmaps(category="RGB-CMY")
    assert SELECTED_NAME in c2d.list_2d_cmaps(category="ColorMap Explorer")
    assert SELECTED_NAME in c2d.list_2d_cmaps(kind="sampled")
    assert "RG" in c2d.list_2d_cmaps(kind="analytic")
    assert SELECTED_NAME in c2d.list_2d_cmaps(source="ColorMap Explorer")


def test_list_2d_cmap_categories_includes_expected_categories():
    categories = c2d.list_2d_cmap_categories()

    assert "RGB" in categories
    assert "CMY" in categories
    assert "RGB-CMY" in categories
    assert "ColorMap Explorer" in categories


def test_save_cmap_image_writes_readable_png_with_requested_dimensions(tmp_path):
    path = tmp_path / "saved_cmap.png"

    c2d.save_cmap_image(c2d.cm.RG.darkened(0.2), path, n=(8, 16))
    image = mpimg.imread(path)

    assert image.shape[:2] == (8, 16)
