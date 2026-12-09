import math

from ttt.analysis.drop_token_context import (
    _write_html,
    _write_markdown,
    annotate_entropy_drop_ranks,
    build_token_context,
    render_highlighted_window,
    summarize_confident_tokens,
)


class TinyTokenizer:
    def decode(self, token_ids):
        return {
            10: " think",
            11: " so",
            12: " =",
            13: "42",
            14: ".",
        }[token_ids[0]]


def _topk(chosen_id, chosen_lp, other_id, other_lp):
    return {str(chosen_id): chosen_lp, str(other_id): other_lp}


def test_build_token_context_maps_tstar_to_token_window():
    rollout = {
        "rollout_idx": 7,
        "token_ids": [10, 11, 12, 13, 14],
        "logprobs_topk": [
            _topk(10, math.log(0.60), 99, math.log(0.30)),
            _topk(11, math.log(0.55), 98, math.log(0.35)),
            _topk(12, math.log(0.95), 97, math.log(0.04)),
            _topk(13, math.log(0.98), 96, math.log(0.01)),
            _topk(14, math.log(0.99), 95, math.log(0.005)),
        ],
    }

    context = build_token_context(
        rollout=rollout,
        t_star=2,
        tokenizer=TinyTokenizer(),
        vocab_size=100,
        before=1,
        after=2,
    )

    assert context["t_star"] == 2
    assert context["window_start"] == 1
    assert context["window_end"] == 5
    assert [tok["position"] for tok in context["tokens"]] == [1, 2, 3, 4]
    assert [tok["token_text"] for tok in context["tokens"]] == [" so", " =", "42", "."]
    assert context["tokens"][1]["is_tstar"] is True
    assert context["tokens"][1]["phase"] == "drop"
    assert context["tokens"][2]["phase"] == "post"


def test_build_token_context_can_include_full_rollout():
    rollout = {
        "rollout_idx": 7,
        "token_ids": [10, 11, 12, 13, 14],
        "logprobs_topk": [
            _topk(10, math.log(0.60), 99, math.log(0.30)),
            _topk(11, math.log(0.55), 98, math.log(0.35)),
            _topk(12, math.log(0.95), 97, math.log(0.04)),
            _topk(13, math.log(0.98), 96, math.log(0.01)),
            _topk(14, math.log(0.99), 95, math.log(0.005)),
        ],
    }

    context = build_token_context(
        rollout=rollout,
        t_star=2,
        tokenizer=TinyTokenizer(),
        vocab_size=100,
        before=1,
        after=1,
        full_context=True,
    )

    assert context["window_start"] == 0
    assert context["window_end"] == 5
    assert context["window_text"] == " think so =42."


def test_summarize_confident_tokens_uses_post_drop_low_entropy_tokens():
    token_rows = [
        {"position": 0, "phase": "pre", "token_text": " think", "H_high": 0.9, "top1_p": 0.7},
        {"position": 1, "phase": "drop", "token_text": " =", "H_high": 0.2, "top1_p": 0.93},
        {"position": 2, "phase": "post", "token_text": "42", "H_high": 0.04, "top1_p": 0.99},
        {"position": 3, "phase": "post", "token_text": ".", "H_high": 0.07, "top1_p": 0.98},
        {"position": 4, "phase": "post", "token_text": " maybe", "H_high": 0.5, "top1_p": 0.82},
    ]

    summary = summarize_confident_tokens(token_rows, top_n=2)

    assert summary["mean_pre_H_high"] == 0.9
    assert summary["mean_post_H_high"] == (0.04 + 0.07 + 0.5) / 3
    assert [tok["token_text"] for tok in summary["most_confident_post_tokens"]] == ["42", "."]


def test_render_highlighted_window_preserves_reading_order_and_marks_drop():
    token_rows = [
        {"phase": "pre", "token_text": "We get "},
        {"phase": "drop", "token_text": "x"},
        {"phase": "post", "token_text": "=42."},
    ]

    rendered = render_highlighted_window(token_rows)

    assert "We get " in rendered
    assert 'class="drop-token"' in rendered
    assert "<strong>x</strong>" in rendered
    assert rendered.index("We get ") < rendered.index("drop-token") < rendered.index("=42.")


def test_entropy_drop_ranks_mark_top_drops_and_largest_drop():
    token_rows = [
        {"position": 0, "phase": "pre", "token_text": "A", "H_high": 1.0},
        {"position": 1, "phase": "pre", "token_text": "B", "H_high": 0.8},
        {"position": 2, "phase": "drop", "token_text": "C", "H_high": 0.1},
        {"position": 3, "phase": "post", "token_text": "D", "H_high": 0.05},
        {"position": 4, "phase": "post", "token_text": "E", "H_high": 0.7},
    ]

    annotate_entropy_drop_ranks(token_rows, top_n=2)

    assert token_rows[0]["entropy_delta"] is None
    assert token_rows[2]["entropy_drop_rank"] == 1
    assert token_rows[2]["is_largest_entropy_drop"] is True
    assert token_rows[1]["entropy_drop_rank"] == 2
    assert token_rows[3]["entropy_drop_rank"] is None

    rendered = render_highlighted_window(token_rows)

    assert 'class="entropy-drop-max drop-token"' in rendered
    assert 'style="' in rendered
    assert "background:" in rendered
    assert 'class="entropy-drop-top"' in rendered


def test_markdown_groups_rollouts_under_problem_statement(tmp_path):
    out_file = tmp_path / "report.md"
    payload = {
        "run_root": "run",
        "tokenizer": "tok",
        "contexts": [
            {
                "pid": "60",
                "rollout_idx": 1,
                "label": "correct",
                "t_star": 1,
                "length": 3,
                "tstar_rel": 1 / 3,
                "method": "z_threshold",
                "drop_z": -2.1,
                "summary": {
                    "mean_pre_H_high": 0.5,
                    "mean_drop_H_high": 0.1,
                    "mean_post_H_high": 0.2,
                    "mean_pre_top1_p": 0.8,
                    "mean_drop_top1_p": 0.9,
                    "mean_post_top1_p": 0.85,
                },
                "tokens": [
                    {"position": 0, "rel_position": -1, "phase": "pre", "token_text": "A", "H_high": 1.0, "top1_p": 0.5, "chosen_p": 0.5, "chosen_rank_in_topk": 1, "entropy_delta": None, "entropy_drop_rank": None, "is_largest_entropy_drop": False},
                    {"position": 1, "rel_position": 0, "phase": "drop", "is_tstar": True, "token_text": "B", "H_high": 0.1, "top1_p": 0.95, "chosen_p": 0.95, "chosen_rank_in_topk": 1, "entropy_delta": -0.9, "entropy_drop_rank": 1, "is_largest_entropy_drop": True},
                    {"position": 2, "rel_position": 1, "phase": "post", "token_text": "C", "H_high": 0.2, "top1_p": 0.9, "chosen_p": 0.9, "chosen_rank_in_topk": 1, "entropy_delta": 0.1, "entropy_drop_rank": None, "is_largest_entropy_drop": False},
                ],
            }
        ],
        "problems": {
            "60": {
                "problem": "Every morning Aya goes for a walk.",
                "gold_answer": "204",
                "dataset": "aime_2024",
            }
        },
        "aggregate": {"confident_post_token_counts": []},
    }

    _write_markdown(out_file, payload)
    text = out_file.read_text()

    assert "## Problem 60" in text
    assert "Every morning Aya goes for a walk." in text
    assert text.index("Every morning Aya") < text.index("### Rollout 1")
    assert "Top 10 Entropy-Dropping Tokens" in text
    assert "class=\"entropy-drop-max drop-token\"" in text


def test_html_report_wraps_markdown_for_browser_viewing(tmp_path):
    md_file = tmp_path / "report.md"
    html_file = tmp_path / "report.html"
    md_file.write_text("# Title\n\n<mark style=\"background: #ff9f9f;\">x</mark>\n")

    _write_html(html_file, md_file.read_text(), title="Report")
    text = html_file.read_text()

    assert "<!doctype html>" in text
    assert "<title>Report</title>" in text
    assert "<mark style=\"background: #ff9f9f;\">x</mark>" in text
