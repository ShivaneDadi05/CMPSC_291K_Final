from ..benchmark import build, literature, make, score
from ..env import prepare
from ..verify import equivalent


def test_small_tasks_are_consistent():
    tasks = build(["adder3", "fanout3"], spares=(4, 100), log=lambda *_: None)
    assert len(tasks) == 4
    for t in tasks:
        assert t["best_known"] >= t["greedy"] - 1e-9 and t["best_known_from"] == "exhaustive"
        for r in t["literature"].values():
            assert r is None or r <= t["best_known"] + 1e-9
    fan = [t for t in tasks if t["circuit"] == "fanout3"][0]
    assert fan["greedy"] == 0 and score(fan, fan["best_known"]) == 1.0 and score(fan, 0.0) == 0.0
    assert score([t for t in tasks if t["circuit"] == "adder3"][0], 0.5) is None


def test_literature_circuits_are_correct():
    for name in ("adder3", "mqft3", "qft3" if False else "qft4"):
        for d in literature(name).values():
            assert equivalent(prepare(make(name)()), d, trials=1)