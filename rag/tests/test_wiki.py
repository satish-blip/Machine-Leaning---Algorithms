from ragkit.config import WikiConfig
from ragkit.wiki import sample_articles, wikitext_to_sections


def test_sections_are_cleaned():
    secs = wikitext_to_sections("X", "{{Infobox}}'''X''' is a thing.<ref>cite</ref>\n== History ==\n"
                                     "[[File:a.jpg|thumb|cap]] Built in [[1900|nineteen hundred]].\n"
                                     "== References ==\n* ref")
    assert [h for h, _ in secs] == ["Introduction", "History"]
    assert secs[0][1] == "X is a thing."
    assert "cap" not in secs[1][1] and "nineteen hundred" in secs[1][1]


def test_sample_skips_redirects_and_namespaces(fake_dump, tmp_path):
    dump, index = fake_dump
    cfg = WikiConfig(backend="local", dump_path=str(dump), index_path=str(index), n_articles=10, min_words=50)
    docs = sample_articles(cfg, tmp_path, progress=lambda m: None)
    titles = {d.title for d in docs}
    assert titles == {"Golden Gate Bridge", "Photosynthesis", "Mount Everest", "Python (programming language)"}
    d = next(d for d in docs if d.title == "Mount Everest")
    assert [s.heading for s in d.sections] == ["Introduction", "History", "Details"]
    assert "1953" in d.text and "Some reference" not in d.text


def test_sample_is_reproducible(fake_dump, tmp_path):
    dump, index = fake_dump
    cfg = WikiConfig(backend="local", dump_path=str(dump), index_path=str(index), n_articles=2, min_words=50)
    a = [d.title for d in sample_articles(cfg, tmp_path, progress=lambda m: None)]
    b = [d.title for d in sample_articles(cfg, tmp_path, progress=lambda m: None)]
    assert a == b and len(a) == 2
