"""Only successfully audited, unchanged outputs can be published."""
import hashlib
import json

FILES = ("decision.json","summary.csv","pairs.csv","years.csv","months.csv",
         "correlation.csv","switches.csv","current_monthly.csv","current_summary.csv")


def fingerprints(folder):
    return {name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in FILES}


def reset(folder):
    for file in ("audit.json","choice.png"):
        (folder/file).unlink(missing_ok=True)


def verified(folder):
    audit = json.loads((folder/"audit.json").read_text(encoding="utf8"))
    if audit.get("status") != "PASS" or audit.get("outputs") != fingerprints(folder):
        raise ValueError("Missing or stale audit")
