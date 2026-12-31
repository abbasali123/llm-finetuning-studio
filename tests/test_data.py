import json

from studio.data import split, validate
from studio.data.formats import render_chat, render_preference


def jl(*rows) -> str:
    return "\n".join(json.dumps(r) if not isinstance(r, str) else r for r in rows)


SFT = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}


def test_valid_sft_rows_pass_with_length_stats():
    rep, rows = validate(
        "sft", jl(SFT, {"messages": [{"role": "system", "content": "s"}, *SFT["messages"]]})
    )
    assert rep.ok and rep.n_valid == 2 and len(rows) == 2 and rep.length["max"] > 0


def test_sft_errors_are_reported_with_line_numbers():
    bad = [
        '{"messages": []}',
        json.dumps(
            {"messages": [{"role": "user", "content": "q"}, {"role": "user", "content": "q2"}]}
        ),
        json.dumps(
            {"messages": [{"role": "robot", "content": "x"}, {"role": "assistant", "content": "y"}]}
        ),
        json.dumps(
            {"messages": [{"role": "user", "content": " "}, {"role": "assistant", "content": "y"}]}
        ),
        "not json",
        "[1, 2]",
    ]
    rep, rows = validate("sft", jl(SFT, *bad))
    assert rows == [SFT] and not rep.ok
    assert {e["line"] for e in rep.errors} == {2, 3, 4, 5, 6, 7}
    assert any("Invalid JSON" in e["message"] for e in rep.errors)


def test_preference_rows():
    ok = {"prompt": "q", "chosen": "good", "rejected": "bad"}
    same = {"prompt": "q", "chosen": "x", "rejected": "x "}
    rep, rows = validate("preference", jl(ok, same, {"prompt": "q"}))
    assert rows == [ok] and len(rep.errors) == 2
    assert "identical" in rep.errors[0]["message"]


def test_classification_labels_balance_and_single_label_warnings():
    rows = [{"text": f"t{i}", "label": "a"} for i in range(30)] + [{"text": "x", "label": "b"}]
    rep, _ = validate("classification", jl(*rows))
    assert rep.labels == {"a": 30, "b": 1} and any("imbalanced" in w for w in rep.warnings)
    rep, _ = validate("classification", jl(*rows[:30]))
    assert any("Only one label" in w for w in rep.warnings)
    rep, _ = validate("classification", jl({"text": "x", "label": True}))
    assert not rep.ok


def test_duplicates_dropped_and_pii_flagged():
    row = {
        "text": "mail me at jane@example.com or call 555-123-4567, ssn 123-45-6789",
        "label": "x",
    }
    rep, rows = validate("classification", jl(row, row))
    assert rep.duplicates == 1 and len(rows) == 1
    assert set(rep.pii) == {"email", "phone", "ssn"} and any(
        "personal data" in w for w in rep.warnings
    )


def test_oversized_rows_rejected():
    rep, rows = validate("classification", jl({"text": "x" * 30_000, "label": "a"}))
    assert not rows and "longer than" in rep.errors[0]["message"]


def test_split_is_deterministic_and_stable_when_data_grows():
    rows = [{"text": f"row {i}", "label": "a"} for i in range(400)]
    t1, v1 = split(rows, 0.1, seed=1)
    t2, v2 = split(list(reversed(rows)), 0.1, seed=1)
    assert sorted(map(json.dumps, v1)) == sorted(map(json.dumps, v2))
    assert 20 < len(v1) < 60 and len(t1) + len(v1) == 400
    more = rows + [{"text": f"new {i}", "label": "a"} for i in range(50)]
    _, v3 = split(more, 0.1, seed=1)
    assert {json.dumps(r) for r in v1} <= {
        json.dumps(r) for r in v3
    }  # nothing leaks from val into train
    t, v = split(rows[:3], 0.1)
    assert v and t


def test_render_formats():
    prompt, completion = render_chat(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
    )
    assert prompt.endswith("<|assistant|>\n") and "hi" in prompt and completion == "yo"
    p, c, r = render_preference({"prompt": "q", "chosen": "a", "rejected": "b"})
    assert p.endswith("<|assistant|>\n") and (c, r) == ("a", "b")
