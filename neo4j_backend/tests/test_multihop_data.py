from neo4j_backend.multihop_data import (
    build_title_index,
    find_mentions,
    looks_numeric,
    page_title,
    strip_disambiguator,
    validate_probe,
)


def test_page_title_unquotes_and_strips_disambiguator():
    assert page_title("/wiki/Woman%27s_Club_(Miami)") == "Woman's Club (Miami)"
    assert strip_disambiguator("Byron Scott (basketball)") == "Byron Scott"


def test_title_index_filters_and_priorities():
    index = build_title_index(
        [
            "/wiki/Paris",
            "/wiki/Paris_(band)",            # stripped single token -> dropped
            "/wiki/Byron_Scott_(basketball)",  # stripped multi token -> kept
            "/wiki/Ace",                     # shorter than 4 chars
            "/wiki/album",                   # lowercase single token
            "/wiki/Album",                   # common lowercase word
            "/wiki/August",                  # calendar word
            "/wiki/1969",                    # numeric
        ],
        common_words={"album"},
    )
    assert index[("Paris",)] == "/wiki/Paris"
    assert index[("Byron", "Scott")] == "/wiki/Byron_Scott_(basketball)"
    for key in [("Ace",), ("album",), ("Album",), ("August",), ("1969",)]:
        assert key not in index


def test_exact_title_beats_stripped_and_ambiguous_dropped():
    index = build_title_index(
        ["/wiki/John_Smith", "/wiki/John_Smith_(actor)",
         "/wiki/Red_River_(film)", "/wiki/Red_River_(Texas)"]
    )
    assert index[("John", "Smith")] == "/wiki/John_Smith"
    assert ("Red", "River") not in index


def test_find_mentions_longest_match_token_boundaries():
    index = build_title_index(
        ["/wiki/New_York_City", "/wiki/York", "/wiki/New_York", "/wiki/Woman's_Club"]
    )
    text = "He moved to New York City , then Yorkshire , then the Woman 's Club ."
    hits = find_mentions(text, index)
    assert hits == [("/wiki/New_York_City", "New York City"),
                    ("/wiki/Woman's_Club", "Woman 's Club")]


def test_single_token_inside_longer_name_is_skipped():
    index = build_title_index(["/wiki/Ireland"])
    assert find_mentions("born in Northern Ireland .", index) == []
    assert find_mentions("born in Ireland .", index) == [("/wiki/Ireland", "Ireland")]


def _validate(question, answer):
    return validate_probe(
        question=question,
        answer=answer,
        passage_b="Pensacola is a city in Florida . It was founded in 1559 .",
        passage_a="Emmitt Smith was born in Pensacola , Florida in 1969 .",
        table_cells=["Player", "Emmitt Smith", "Dallas Cowboys"],
        b_page_id="/wiki/Pensacola,_Florida",
        row_cells=["Emmitt Smith", "Dallas Cowboys"],
    )


def test_validate_probe_accepts_good_item():
    assert _validate("When was the birthplace of Emmitt Smith founded ?", "1559") == []


def test_validate_probe_rejections():
    assert "answer_not_verbatim_in_b" in _validate("When was Emmitt Smith's city founded?", "1560")
    assert "answer_in_passage_a" in _validate("Where is Emmitt Smith's birthplace?", "Florida")
    assert "question_names_b_title" in _validate("When was Pensacola, Florida founded?", "1559")
    assert "question_missing_row_entity" in _validate("When was the city founded?", "1559")
    assert "answer_in_question" in _validate("Was Emmitt Smith's city founded in 1559?", "1559")


def test_looks_numeric():
    assert looks_numeric("3,500") and looks_numeric("twice") and looks_numeric("10 years")
    assert not looks_numeric("Jerry")
