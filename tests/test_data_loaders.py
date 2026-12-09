from ttt.data import loaders


def test_aime_all_loader_prefixes_year_ids(monkeypatch):
    rows = {
        "aime_2024": [
            (0, {"id": "63", "problem": "P24", "answer": "385"}),
        ],
        "aime_2025": [
            (0, {"id": "14", "question": "P25", "answer": "735"}),
        ],
        "aime_2026": [
            (0, {"problem_idx": 30, "problem": "P26", "answer": "393"}),
        ],
    }

    def fake_load_rows(dataset_name):
        yield from rows[dataset_name]

    monkeypatch.setattr(loaders, "_load_rows", fake_load_rows)

    problems = loaders.load_problems("aime_all", prompt_format=None)

    assert [p["id"] for p in problems] == ["2024:63", "2025:14", "2026:30"]
    assert [p["dataset"] for p in problems] == ["aime_all"] * 3
    assert [p["problem"] for p in problems] == ["P24", "P25", "P26"]
    assert [p["gold_answer"] for p in problems] == ["385", "735", "393"]
