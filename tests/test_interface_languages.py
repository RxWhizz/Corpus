"""The application and the review page say everything in Spanish and in English."""

import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REVIEW_PAGE = (ROOT / "training" / "review_proposals.html").read_text(encoding="utf-8")


def evaluate(code):
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    done = subprocess.run(
        ["node", "-"], input=code, cwd=ROOT, capture_output=True, encoding="utf-8", timeout=30, check=False
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def app_texts():
    return evaluate("console.log(JSON.stringify(require('./i18n.js').TRANSLATIONS))")


def review_texts():
    declaration = re.search(r"const TEXTS=\{.*?\n\s*.*?\}\};\n", REVIEW_PAGE, re.S).group(0)
    return evaluate(declaration + "console.log(JSON.stringify(TEXTS))")


class Tagged(HTMLParser):
    """Collects the text written in the page for each translated element."""

    def __init__(self, page, attribute):
        super().__init__()
        self.attribute, self.key, self.found, self.placeholders = attribute, None, [], []
        self.feed(page)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.key = attrs.get(self.attribute)
        if "data-i18n-placeholder" in attrs:
            self.placeholders.append((attrs["data-i18n-placeholder"], attrs["placeholder"]))

    def handle_data(self, data):
        if self.key:
            self.found.append((self.key, data))
            self.key = None


@pytest.mark.parametrize("texts", [app_texts, review_texts])
def test_both_languages_have_the_same_texts_and_values(texts):
    texts = texts()
    assert set(texts) == {"es", "en"}
    assert set(texts["es"]) == set(texts["en"])
    for key, spanish in texts["es"].items():
        english = texts["en"][key]
        assert spanish.strip() and english.strip(), key
        assert set(re.findall(r"\{\w+\}", spanish)) == set(re.findall(r"\{\w+\}", english)), key


def test_the_text_written_in_the_pages_is_the_english_one():
    app, page = app_texts()["en"], Tagged((ROOT / "index.html").read_text(encoding="utf-8"), "data-i18n")
    assert len(page.found) > 60
    for key, text in page.found + page.placeholders:
        assert app[key] == text
    review = review_texts()["en"]
    for key, text in Tagged(REVIEW_PAGE, "data-t").found:
        assert review[key] == text


def test_every_text_the_code_asks_for_exists():
    code = "".join((ROOT / name).read_text(encoding="utf-8") for name in ("render.js", "main.js"))
    known = app_texts()["en"]
    used = set(re.findall(r"\bt\('([^']+)'", code))
    used |= set(re.findall(r"'((?:%s)\.\w+)'" % "|".join({key.split(".")[0] for key in known}), code))
    assert len(used) > 80
    assert used <= set(known)
    shapes = re.findall(r'<option value="(\w+)" data-i18n="option\.\w+">', (ROOT / "index.html").read_text(encoding="utf-8"))
    assert {f"hint.{shape}" for shape in ("spheres", "pellets", "decorated", "generic")} <= set(known)
    assert {"spheres", "pellets", "decorated", "generic"} <= set(shapes)

    script = REVIEW_PAGE.split("applyLang", 1)[0].split("const LANG_KEY", 1)[1]
    asked = set(re.findall(r"\b(?:tr|say)\('(\w+)'", script))
    assert asked and asked <= set(review_texts()["en"])


def test_no_text_is_left_in_only_one_language():
    accents = re.compile(r"[áéíóúñ¿¡]")
    for name in ("render.js", "main.js"):
        assert not accents.search((ROOT / name).read_text(encoding="utf-8")), name


def test_the_messages_of_the_analysis_are_translated():
    source = (ROOT / "corpus" / "review" / "scoring.py").read_text(encoding="utf-8")
    messages = re.findall(r'warnings\.append\("([^"]+)"\)', source)
    source = (ROOT / "corpus" / "metrology" / "statistics.py").read_text(encoding="utf-8")
    messages += re.findall(r'"normality_hint": "([^"]+)"', source) + ["roughly_normal", "check_distribution"]
    assert len(messages) >= 8
    for language in app_texts().values():
        assert {f"backend.{message}" for message in messages} <= set(language)


@pytest.mark.parametrize(
    ("saved", "system", "expected"),
    [
        (None, "es-MX", "es"),
        (None, "es", "es"),
        (None, "en-US", "en"),
        (None, "fr-FR", "en"),
        (None, "", "en"),
        ("en", "es-ES", "en"),
        ("es", "en-US", "es"),
        ("xx", "es-ES", "es"),
    ],
)
def test_the_saved_language_wins_over_the_one_of_the_system(saved, system, expected):
    arguments = f"({json.dumps(saved)},{json.dumps(system)})"
    assert evaluate(f"console.log(JSON.stringify(require('./i18n.js').initialLanguage{arguments}))") == expected


def test_the_installed_application_includes_the_texts():
    files = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))["build"]["files"]
    assert "i18n.js" in files
