from app.runtime import demo


def test_offline_demo_full_flow(tmp_path, capsys):
    db = tmp_path / "demo.db"
    out = tmp_path / "trace.md"

    assert demo.main(["--db", str(db), "--out", str(out)]) == 0

    printed = capsys.readouterr().out
    assert "waiting_approval" in printed
    assert "approve wait #" in printed
    assert "-> finished" in printed

    notes = (tmp_path / "demo_notes.txt").read_text(encoding="utf-8")
    assert demo.DEMO_CODE in notes

    trace = out.read_text(encoding="utf-8")
    assert "python_execute" in trace
    assert "waiting_approval" in trace
    assert "**finished**" in trace
