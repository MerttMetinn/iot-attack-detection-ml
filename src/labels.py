"""Step 2 - label normalization and derivation of the three targets.

Canonical source of truth for this project
------------------------------------------
No separate ATTACK_STEPS file was supplied by the instructor. The supplied
CSVs, however, already carry an ``attack_step`` column, and Step 1 verified
that the mapping ``attack_name -> (attack_step, attack_flag)`` is 1:1 and
identical in both partitions (34 names, zero ambiguity, 46,686,579 rows).
That mapping is therefore adopted as the canonical ATTACK_STEPS mapping and
hard-coded below, so the notebook no longer depends on the raw ``attack_step``
column: ``attack_flag`` and ``attack_step`` are both *derived* from the
canonical ``attack_name``.

Normalization is still applied defensively (lowercase, trim, unify separators,
merge the known spelling variants). On this dataset it changes nothing - the
raw labels are already canonical - and ``normalization_report`` records that
explicitly.
"""
from __future__ import annotations

import re

# --------------------------------------------------------------------------
# Canonical ATTACK_STEPS mapping (derived from the data - see module docstring)
# --------------------------------------------------------------------------
ATTACK_STEPS: dict[str, str] = {
    # ---- benign --------------------------------------------------------
    "benign": "benign",
    # ---- reconnaissance (5) --------------------------------------------
    "recon-hostdiscovery": "reconnaissance",
    "recon-osscan": "reconnaissance",
    "recon-pingsweep": "reconnaissance",
    "recon-portscan": "reconnaissance",
    "vulnerabilityscan": "reconnaissance",
    # ---- infection (8) -------------------------------------------------
    "browserhijacking": "infection",
    "commandinjection": "infection",
    "dictionarybruteforce": "infection",
    "dns_spoofing": "infection",
    "mitm-arpspoofing": "infection",
    "sqlinjection": "infection",
    "uploading_attack": "infection",
    "xss": "infection",
    # ---- persistence (1) -----------------------------------------------
    "backdoor_malware": "persistence",
    # ---- action (19) ---------------------------------------------------
    "ddos-ack_fragmentation": "action",
    "ddos-http_flood": "action",
    "ddos-icmp_flood": "action",
    "ddos-icmp_fragmentation": "action",
    "ddos-pshack_flood": "action",
    "ddos-rstfinflood": "action",
    "ddos-slowloris": "action",
    "ddos-syn_flood": "action",
    "ddos-synonymousip_flood": "action",
    "ddos-tcp_flood": "action",
    "ddos-udp_flood": "action",
    "ddos-udp_fragmentation": "action",
    "dos-http_flood": "action",
    "dos-syn_flood": "action",
    "dos-tcp_flood": "action",
    "dos-udp_flood": "action",
    "mirai-greeth_flood": "action",
    "mirai-greip_flood": "action",
    "mirai-udpplain": "action",
}

STEP_ORDER = ["benign", "reconnaissance", "infection", "persistence", "action"]
BENIGN_NAME = "benign"
N_CANONICAL_CLASSES = 34

# Spelling variants explicitly named in the assignment, plus the forms that
# differ from our canonical spelling only by separator placement.
ALIASES: dict[str, str] = {
    "benigntraffic": "benign",
    "benign_traffic": "benign",
    "ddos-rstfin_flood": "ddos-rstfinflood",
    "ddos-rstfinflood": "ddos-rstfinflood",
    "dictionary_brute_force": "dictionarybruteforce",
    "dictionarybruteforce": "dictionarybruteforce",
    "mitm-arp_spoofing": "mitm-arpspoofing",
    "dns-spoofing": "dns_spoofing",
    "uploading-attack": "uploading_attack",
    "backdoor-malware": "backdoor_malware",
    "browser_hijacking": "browserhijacking",
    "command_injection": "commandinjection",
    "sql_injection": "sqlinjection",
    "vulnerability_scan": "vulnerabilityscan",
    "mirai-udp_plain": "mirai-udpplain",
}

_WS = re.compile(r"\s+")


def normalize_label(raw: str) -> str:
    """lowercase, trim, collapse whitespace, unify separators, apply aliases.

    Separator policy: whitespace becomes '_'; the family prefix separator
    stays '-' (ddos-, dos-, mirai-, recon-, mitm-), everything else '_'.
    """
    if raw is None:
        return raw
    s = _WS.sub(" ", str(raw)).strip().lower()
    s = s.replace(" ", "_")
    s = re.sub(r"[_-]{2,}", "_", s)
    s = ALIASES.get(s, s)
    if s in ATTACK_STEPS:
        return s
    # last resort: separator-insensitive match against the canonical names
    squashed = re.sub(r"[^a-z0-9]", "", s)
    for canon in ATTACK_STEPS:
        if re.sub(r"[^a-z0-9]", "", canon) == squashed:
            return canon
    return s  # unmapped - the caller must resolve it explicitly


def attack_step_of(name: str) -> str:
    return ATTACK_STEPS[name]


def attack_flag_of(name: str) -> int:
    """0 = Benign, 1 = Attack (any of the 33 attack types)."""
    return 0 if name == BENIGN_NAME else 1


# --------------------------------------------------------------------------
# vectorised helpers
# --------------------------------------------------------------------------
def normalize_series(s):
    """Normalize a pandas Series of raw labels (vectorised fast path)."""
    import pandas as pd

    out = (s.astype("string")
            .str.strip()
            .str.lower()
            .str.replace(r"\s+", "_", regex=True)
            .str.replace(r"[_-]{2,}", "_", regex=True))
    out = out.replace(ALIASES)
    unknown = sorted(set(out.dropna().unique()) - set(ATTACK_STEPS))
    if unknown:  # slow path only for the few values that did not match
        fixed = {u: normalize_label(u) for u in unknown}
        out = out.replace(fixed)
    return pd.Series(out, index=s.index, name=s.name)


def derive_targets(df, name_col: str = "attack_name", inplace: bool = False):
    """Return df with normalized attack_name plus derived attack_flag/attack_step.

    Both other targets are derived from the canonical attack_name only - one
    target is never used to predict another (assignment section 4.1).
    """
    import pandas as pd

    out = df if inplace else df.copy()
    canon = normalize_series(out[name_col])
    out[name_col] = pd.Categorical(canon, categories=sorted(ATTACK_STEPS))
    out["attack_flag"] = (canon != BENIGN_NAME).astype("int8")
    out["attack_step"] = pd.Categorical(
        canon.map(ATTACK_STEPS), categories=STEP_ORDER
    )
    return out


def normalization_report(raw_counts: dict) -> dict:
    """Compare raw label values against canonical ones.

    raw_counts: {raw_label: n_records}
    """
    rows, changed, unmapped = [], 0, []
    canon_counts: dict[str, int] = {}
    for raw, n in raw_counts.items():
        canon = normalize_label(raw)
        ok = canon in ATTACK_STEPS
        if not ok:
            unmapped.append(raw)
        if canon != raw:
            changed += n
        rows.append({
            "raw_label": raw,
            "canonical_label": canon,
            "changed": canon != raw,
            "mapped": ok,
            "attack_step": ATTACK_STEPS.get(canon),
            "attack_flag": None if not ok else attack_flag_of(canon),
            "n_records": n,
        })
        canon_counts[canon] = canon_counts.get(canon, 0) + n
    return {
        "rows": rows,
        "n_raw_labels": len(raw_counts),
        "n_canonical_labels": len(canon_counts),
        "n_records_relabelled": changed,
        "unmapped_labels": unmapped,
        "canonical_counts": canon_counts,
    }


def assert_canonical(labels) -> None:
    """Hard check: exactly the 34 canonical classes, nothing else."""
    got = set(labels)
    expected = set(ATTACK_STEPS)
    missing, extra = expected - got, got - expected
    assert not extra, "unmapped / unexpected labels: %s" % sorted(extra)
    assert not missing, "missing canonical classes: %s" % sorted(missing)
    assert len(expected) == N_CANONICAL_CLASSES, len(expected)


# sanity checks at import time - cheap, and they protect the whole pipeline
assert len(ATTACK_STEPS) == N_CANONICAL_CLASSES, len(ATTACK_STEPS)
assert set(ATTACK_STEPS.values()) == set(STEP_ORDER)
assert sum(1 for v in ATTACK_STEPS.values() if v == "benign") == 1
