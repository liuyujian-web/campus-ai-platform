"""Static semantics/style checks only: not a browser, reader or WCAG audit."""
from html.parser import HTMLParser
from pathlib import Path
import re
import unittest


PAGE = (Path(__file__).resolve().parents[1] / "app/static/index.html").read_text(encoding="utf-8")


class Elements(HTMLParser):
    def __init__(self):
        super().__init__()
        self.nodes = []
        self.feed(PAGE)

    def handle_starttag(self, tag, attrs):
        self.nodes.append((tag, dict(attrs)))


def contrast(a, b):
    def luminance(color):
        channels = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        linear = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in channels]
        return sum(v * weight for v, weight in zip(linear, (.2126, .7152, .0722)))
    values = sorted((luminance(a), luminance(b)))
    return (values[1] + .05) / (values[0] + .05)


class PageAccessibilityTests(unittest.TestCase):
    def setUp(self):
        self.nodes = Elements().nodes
        self.ids = {attrs["id"]: (tag, attrs) for tag, attrs in self.nodes if "id" in attrs}

    def test_unique_ids_and_resolved_semantic_references(self):
        ids = [attrs["id"] for _, attrs in self.nodes if "id" in attrs]
        self.assertEqual(len(ids), len(set(ids)))
        for _, attrs in self.nodes:
            for attribute in ("aria-labelledby", "aria-describedby", "for"):
                for target in attrs.get(attribute, "").split():
                    self.assertIn(target, self.ids, (attribute, target))

    def test_labels_error_associations_and_language(self):
        self.assertIn(("html", {"lang": "zh-CN"}), self.nodes)
        labels = {attrs["for"] for tag, attrs in self.nodes if tag == "label"}
        self.assertTrue({"uid", "txt", "k"} <= labels)
        for field, error in (("uid", "uidError"), ("txt", "textError")):
            attrs = self.ids[field][1]
            self.assertIn(error, attrs["aria-describedby"].split())
            self.assertEqual(attrs["aria-invalid"], "false")

    def test_skip_link_sections_and_heading_structure(self):
        self.assertTrue(any(tag == "a" and attrs.get("href") == "#mainContent" for tag, attrs in self.nodes))
        self.assertEqual(self.ids["mainContent"][1]["tabindex"], "-1")
        self.assertEqual(sum(tag == "h1" for tag, _ in self.nodes), 1)
        for tag, attrs in self.nodes:
            if tag == "section":
                self.assertEqual(self.ids[attrs["aria-labelledby"]][0], "h2")

    def test_table_has_named_focusable_scroll_region_and_headers(self):
        region = next(attrs for tag, attrs in self.nodes if attrs.get("class") == "table-scroll")
        self.assertEqual(region["role"], "region")
        self.assertEqual(region["tabindex"], "0")
        self.assertIn("aria-labelledby", region)
        self.assertEqual(sum(tag == "caption" for tag, _ in self.nodes), 1)
        headers = [attrs for tag, attrs in self.nodes if tag == "th"]
        self.assertEqual(len(headers), 5)
        self.assertTrue(all(attrs.get("scope") == "col" for attrs in headers))

    def test_buttons_have_explicit_types_and_no_positive_tabindex(self):
        for tag, attrs in self.nodes:
            if tag == "button":
                self.assertIn(attrs["type"], ("button", "submit"))
            self.assertLessEqual(int(attrs.get("tabindex", "0")), 0)

    def test_responsive_and_focus_rules_present_not_layout_proof(self):
        for rule in ("minmax(min(100%,250px),1fr)", ".table-scroll{max-width:100%;overflow-x:auto;",
                     "@media(max-width:600px)", ":focus-visible{outline:3px solid var(--focus)",
                     "@media(forced-colors:active)", "min-height:44px", "overflow-wrap:anywhere"):
            self.assertIn(rule, PAGE)

    def test_selected_color_pairs_not_whole_page_certification(self):
        colors = dict(re.findall(r"--([\w-]+):(#[0-9a-f]{6})", PAGE))
        self.assertAlmostEqual(contrast("#000000", "#ffffff"), 21)
        for background in (colors["bg"], colors["card"], "#12161b"):
            for foreground in (colors["fg"], colors["dim"], colors["ok"], colors["warn"], colors["bad"], "#ff9b9e"):
                self.assertGreaterEqual(contrast(foreground, background), 4.5, (foreground, background))
            for foreground in (colors["focus"], colors["control-line"]):
                self.assertGreaterEqual(contrast(foreground, background), 3)
        self.assertGreaterEqual(contrast("#ffffff", colors["button"]), 4.5)


if __name__ == "__main__":
    unittest.main()
