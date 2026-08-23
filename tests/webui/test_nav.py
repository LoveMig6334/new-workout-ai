from webui.nav import NAV_ITEMS, sidebar_css


def test_nav_has_exactly_home_and_log():
    assert [key for key, _, _ in NAV_ITEMS] == ["home", "log"]
    assert [label for _, label, _ in NAV_ITEMS] == ["Home", "Log"]


def test_collapsed_css_hides_the_sidebar():
    css = sidebar_css(True)
    assert '[data-testid="stSidebar"]' in css
    assert "display: none" in css
    assert css.startswith("<style>") and css.endswith("</style>")


def test_expanded_css_is_inert():
    assert "display: none" not in sidebar_css(False)
