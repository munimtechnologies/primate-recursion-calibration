# Copyright 2026 MV2, Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
# Made with AI agents working in MV2's name.
"""Job gate for Amendment 2 (AMENDMENT-2-STRONG-REGULAR.md) of primate-recursion-calibration.

1. Downloads grammars.py, recursion_test.py, fetch_data.py and results/real/real_results.json
   (saved as orig_real_results.json) from commit 4cc00a5fbe25737d6fd048bbbe4fb49088ca8e30 of
   munimtechnologies/primate-recursion-calibration: the code and numbers of the registered
   real-data run. A commit-addressed URL cannot change, so no further pin is needed; SHA-256 of
   each file is recorded.
2. Waits until AMENDMENT-2-STRONG-REGULAR.md, strong_regular.py, test_strong_regular.py and
   gate_strong.py on GitHub main equal the job's own copies (CRLF normalised), so the plan and
   decision rules are public before any model is fitted. Waits at most 80 minutes. Stdlib only.
Usage: python gate_strong.py /out"""
import hashlib
import json
import os
import sys
import time
import urllib.request

REPO = "https://raw.githubusercontent.com/munimtechnologies/primate-recursion-calibration/"
COMMIT = "4cc00a5fbe25737d6fd048bbbe4fb49088ca8e30"
PINNED = {"grammars.py": "grammars.py", "recursion_test.py": "recursion_test.py",
          "fetch_data.py": "fetch_data.py",
          "results/real/real_results.json": "orig_real_results.json"}
OWN = ["AMENDMENT-2-STRONG-REGULAR.md", "strong_regular.py", "test_strong_regular.py",
       "gate_strong.py"]


def norm(blob):
    return blob.replace(b"\r\n", b"\n")


def sha(blob):
    return hashlib.sha256(norm(blob)).hexdigest()


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "research-gate/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def get_pinned():
    lines, ok = [], True
    for path, local in sorted(PINNED.items()):
        try:
            blob = norm(fetch(REPO + COMMIT + "/" + path))
        except Exception as exc:  # noqa: BLE001
            lines.append("%s fetch failed: %s" % (path, exc))
            ok = False
            continue
        with open(local, "wb") as fh:
            fh.write(blob)
        lines.append("%s @ %s -> %s sha256 %s (%d bytes)" % (path, COMMIT[:7], local, sha(blob),
                                                           len(blob)))
    return ok, lines


def check_own():
    ok, lines = True, []
    for name in OWN:
        with open(name, "rb") as fh:
            lm = sha(fh.read())
        try:
            rm = sha(fetch(REPO + "main/" + name + "?t=%d" % int(time.time())))
        except Exception as exc:  # noqa: BLE001
            lines.append("%s local %s remote fetch failed: %s" % (name, lm, exc))
            ok = False
            continue
        lines.append("%s local %s remote %s %s" % (name, lm, rm, "same" if lm == rm else "DIFFERENT"))
        ok = ok and lm == rm
    return ok, lines


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    deadline = time.time() + 80 * 60
    while True:
        ok1, lines1 = get_pinned()
        ok2, lines2 = check_own()
        lines = lines1 + lines2
        print("\n".join(lines), flush=True)
        if ok1 and ok2:
            break
        if time.time() > deadline:
            print("GATE_STOP: pinned code not fetched or plan not public after 80 min; nothing "
                  "computed", flush=True)
            return 1
        print("gate waiting (retry in 5 min)", flush=True)
        time.sleep(300)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "gate_strong.json"), "w") as fh:
        json.dump({"gate": lines, "commit": COMMIT,
                   "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, fh, indent=1)
    print("pinned code fetched; plan and code are public and identical", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
