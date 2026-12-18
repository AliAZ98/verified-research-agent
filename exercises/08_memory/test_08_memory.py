def test_window_and_format(target):
    m = target.SlidingMemory(max_turns=2)
    for i in range(3):
        m.add("user", f"q{i}")
    ctx = m.context("q3")
    assert ctx == "user: q1\nuser: q2\n\nCurrent request: q3"
    assert target.SlidingMemory().context("hi") == "Current request: hi"


def test_truncation(target):
    m = target.SlidingMemory(max_chars=10)
    m.add("assistant", "x" * 50)
    assert m.context("next").startswith("assistant: " + "x" * 10 + "…")


def test_secrets_never_stored(target):
    m = target.SlidingMemory()
    m.add("user", "my key is hf_abcdefghijklmnopqrstuv and sk-ABCDEFGHIJKLMNOPQR")
    m.remember("token", "ghp_abcdefghijklmnopqrstuvwxyz")
    assert "hf_abc" not in m.context("x") and "sk-ABC" not in m.context("x")
    assert m.recall("token") == "[REDACTED]" and m.recall("missing") is None
