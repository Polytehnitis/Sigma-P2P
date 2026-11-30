"""Smoke test of the bindings: `maturin develop && python tests/test_engine.py`."""

import sigma


def test_decides_explains_and_answers():
    e = sigma.Engine()
    e.add_table_skill(
        "dry",
        [("GoalDry", 2, "goal"), ("Rain", 2, "context"), ("Umbrella", 2, "action")],
        [1, 1, 1, 1, 1, 0.2, 1, 9],
    )
    e.push_goal("GoalDry")
    e.set("Rain", 1)
    out = e.cycle()
    assert out["selected_action"] == "Umbrella", out
    assert out["motor"] == ["Umbrella"]
    assert "for     dry" in e.explain("Umbrella")
    assert e.working_memory() == [("Rain", 1)]
    assert "cycles 0" in e.command("stats")
    k = sigma.Engine(starting_knowledge=True)
    node, attrs = k.ask("smem-question-answering", [("krfID", "BrennaArgall")])
    assert node == "BrennaArgall" and ("officeLocation", ["TechRoomM194"]) in attrs
    assert "47" in (k.answer("what is 40 plus 7?") or "")


if __name__ == "__main__":
    test_decides_explains_and_answers()
    print("ok")
