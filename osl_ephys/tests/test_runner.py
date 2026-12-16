"""The parallel runner: logs, failure isolation and the summary."""

import csv
import time
from pathlib import Path

from osl_ephys.pipeline import runner


def process(item):
    """A session that succeeds, warns or fails depending on its id."""
    print(f"verbose output for {item['id']}")
    if item["id"] == "slow":
        time.sleep(0.2)
    elif item["id"] == "partial":
        runner.warning("no ICA components were rejected")
    elif item["id"] == "broken":
        raise ValueError("cannot read the raw file")
    runner.log("done")


def test_runner_isolates_failures_and_summarizes(tmp_path):
    items = [{"id": "slow"}, {"id": "partial"}, {"id": "broken"}, {"id": "fine"}]
    log_dir = tmp_path / "logs"
    reported = []

    results = runner.run(
        process,
        items,
        n_workers=2,
        log_dir=log_dir,
        report=lambda i: reported.append(len(i)),
    )

    status = {id_: s for id_, s, _, _ in results}
    assert status == {
        "slow": "ok",
        "partial": "partial",
        "broken": "failed",
        "fine": "ok",
    }
    assert reported == [4]

    # A log per item; the failed one is renamed and holds the error
    assert (log_dir / "slow.log").exists()
    assert (log_dir / "fine.log").read_text().count("verbose output for fine") == 1
    assert not (log_dir / "broken.log").exists()
    assert "cannot read the raw file" in (log_dir / "broken.log.err").read_text()

    with open(log_dir / "summary.csv") as f:
        rows = {r["id"]: r for r in csv.DictReader(f)}
    assert rows["partial"]["status"] == "partial"
    assert "no ICA components" in rows["partial"]["message"]
    assert rows["broken"]["message"].startswith("ValueError")


def test_runner_runs_a_function_defined_in_a_notebook(tmp_path):
    """A function defined in __main__ without a file reaches the workers."""
    import subprocess
    import sys
    import textwrap

    # python -c runs its code in a __main__ without a file, as a notebook
    # does: a spawned worker cannot import a function defined there by name
    code = textwrap.dedent(
        f"""
        from osl_ephys.pipeline import runner

        def process(item):
            runner.log("ran " + item["id"])

        results = runner.run(process, [{{"id": "a"}}], n_workers=1, log_dir={str(tmp_path)!r})
        print(results[0][1])
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )
    assert out.stdout.strip().splitlines()[-1] == "ok", out.stderr
    assert "ran a" in (tmp_path / "a.log").read_text()


def test_a_script_needs_no_main_guard(tmp_path):
    """The workers do not run the script that started them again: neither its
    other lines, nor (recursively) its call to the runner."""
    import subprocess
    import sys
    import textwrap

    script = tmp_path / "script.py"
    script.write_text(
        textwrap.dedent(
            f"""
            from osl_ephys.pipeline import runner

            print("script run")

            class Session:
                name = "from the script"

            def process(item):
                runner.log(item["session"].name)

            items = [{{"id": i, "session": Session()}} for i in "ab"]
            results = runner.run(
                process, items, n_workers=1, log_dir={str(tmp_path)!r},
                maxtasksperchild=1,
            )
            print(__file__)
            print([r[1] for r in results])
            """
        )
    )
    out = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=300
    )
    lines = out.stdout.strip().splitlines()
    assert lines[-2:] == [str(script), "['ok', 'ok']"], out.stderr
    assert lines.count("script run") == 1
    assert "from the script" in (tmp_path / "b.log").read_text()
