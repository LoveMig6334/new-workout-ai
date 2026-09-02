from webui.theme import page_css


def test_page_css_caps_video_images_at_the_video_height():
    css = page_css(240)
    assert css.startswith("<style>") and css.endswith("</style>")
    assert "max-height: 240px" in css
    assert '[data-testid="stImage"] img' in css


def test_page_css_hides_the_deploy_button_and_tightens_padding():
    css = page_css(300)
    assert "stAppDeployButton" in css
    assert ".block-container" in css


def test_page_css_hides_streamlits_auto_multipage_nav():
    # `src/webui/pages/` is a package, but Streamlit lists any `pages/` dir
    # beside app.py as multipage entries ("app / home / log") in the sidebar.
    assert "stSidebarNav" in page_css(200)
