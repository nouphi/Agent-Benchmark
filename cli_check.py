"""Exercise the public package entry point. Expected values stay in the parent."""

from __future__ import annotations

import json
import subprocess
import time

from windows_job import job_process


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)


def check_cli(command, work, env, checks, timeout):
    start = time.monotonic()
    completed = []
    details = {"passed": False, "checks_passed": completed, "command": command}
    cases = checks["cases"]

    def require(ok, message):
        if not ok:
            raise ValueError(message)

    def invoke(mode, source, dest, expected_rc=0):
        details["stage"] = mode
        with job_process(
            [*command, mode, str(source), str(dest)],
            cwd=work,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as proc:
            out, err = proc.communicate(timeout=max(0.01, timeout - (time.monotonic() - start)))
        details.update(returncode=proc.returncode, stderr_tail=err[-800:].decode("utf8", "replace"))
        require(proc.returncode == expected_rc, f"expected exit {expected_rc}")
        if expected_rc:
            require(err.strip(), "missing error diagnostic")
        if mode != "diff" or expected_rc:
            require(not out, "unexpected stdout")
        return out

    def row(key, rev, index):
        return dict(key=key, rev=rev, payload=None if index is None else cases[index]["payload"])

    def check_state(path, expected):
        records = [row(k, *expected[k]) for k in sorted(expected)]
        results = {k: cases[i]["answer"] for k, (_, i) in expected.items() if i is not None}
        require(
            canonical(json.loads(path.read_text("utf8")))
            == canonical(dict(records=records, results=results)),
            "unexpected records or computed answers",
        )

    def put(file, rows):
        file.write_bytes(("\ufeff\r\n" + "\r\n\r\n".join(map(canonical, rows)) + "\r\n").encode())

    def reject(mode, source, state):
        before = state.read_bytes()
        invoke(mode, source, state, 2)
        require(state.read_bytes() == before, "state changed on failure")

    try:
        incoming = work / "batch 数据"
        nested = incoming / "day one"
        nested.mkdir(parents=True)
        old, new = work / "old state.json", work / "new state.json"
        expected = {f"job-{i}": (3, i) for i in range(len(cases))}
        expected.update({"旧": (5, None), "retire": (2, 0)})
        put(nested / "one.jsonl", [row(k, *v) for k, v in reversed(expected.items())])
        put(incoming / "later.jsonl", [row("job-0", 2, 1), row("job-0", 3, 0), row("旧", 1, 0)])
        (incoming / "ignore.txt").write_bytes(b"not JSON")
        invoke("build", incoming, old)
        check_state(old, expected)
        completed.append("recursive build and domain cases")
        original = old.read_bytes()
        new.write_bytes(original)
        changes = work / "changes"
        changes.mkdir()
        shard = changes / "delta.jsonl"
        put(
            shard,
            [
                row("job-0", 4, 1),
                row("retire", 3, None),
                row("旧", 4, 1),
                row("job-1", 7, 1),
                row("added", 1, 2),
            ],
        )
        invoke("update", changes, new)
        expected.update({"job-0": (4, 1), "job-1": (7, 1), "retire": (3, None), "added": (1, 2)})
        check_state(new, expected)
        after = new.read_bytes()
        completed.append("incremental merge and deletion")
        invoke("update", changes, new)
        require(new.read_bytes() == after, "replay changed bytes")
        completed.append("idempotence")
        diff = json.loads(invoke("diff", old, new))
        require(diff == dict(added=["added"], removed=["retire"], changed=["job-0"]), "incorrect diff")
        require(old.read_bytes() == original and new.read_bytes() == after, "diff modified input")
        completed.append("semantic diff")
        put(shard, [row("job-0", 4, 0)])
        reject("update", changes, new)
        put(shard, [row("stale", 3, 0), row("stale", 1, 1), row("stale", 1, 2)])
        reject("build", changes, new)
        completed.append("revision collisions")
        put(shard, [row("bad", True, 1)])
        reject("update", changes, new)
        shard.write_bytes(b'{"invalid":')
        reject("build", changes, new)
        reject("update", work / "absent", new)
        completed.append("invalid input and rollback")
        tampered = json.loads(original)
        tampered["results"]["job-0"] = cases[1]["answer"]
        old.write_text(canonical(tampered), encoding="utf8")
        reject("diff", old, new)
        put(shard, [])
        reject("update", changes, old)
        completed.append("state integrity")
        invoke("build", changes, old)
        check_state(old, {})
        completed.append("empty batch")
        details.update(passed=True, returncode=0)
    except subprocess.TimeoutExpired:
        details.update(timed_out=True, failure="timeout")
    except (ValueError, OSError, TypeError) as exc:
        details["failure"] = str(exc)
    details["elapsed_sec"] = round(time.monotonic() - start, 3)
    return details
