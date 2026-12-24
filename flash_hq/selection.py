# SPDX-License-Identifier: Apache-2.0
"""Frozen structural checks and Noise A candidate ranking."""
from __future__ import annotations

from collections import Counter
import itertools
import math
from numbers import Integral
import re
import warnings

from ._runtime.lm import contract
from ._runtime.lm.stages import completed_abc_prefix
from ._runtime.options import score_metas


def expected_frames(duration):
    seconds = float(duration)
    if not math.isfinite(seconds) or not 2 <= round(seconds * 25) <= 15000:
        raise ValueError("Duration must cover at least two frames, up to 600 seconds")
    return round(seconds * 25)


def structure(plan, abc, events, requested_duration, *, exact=False):
    expected_frames(requested_duration)
    plan_checks = {"closed": plan.strip().startswith("<think>") and plan.strip().endswith("</think>")}
    meta = {}
    try:
        meta = contract.parse_cot_metadata(plan)
        delta = abs(float(meta.get("duration", 0)) - float(requested_duration))
        plan_checks.update(yaml_mapping=True, caption=bool(meta.get("caption")),
                           duration=delta == 0 if exact else delta <= .1 + 1.e-12)
    except (ValueError, TypeError):
        plan_checks["yaml_mapping"] = False
    try:
        metas = score_metas(abc)
    except (ValueError, TypeError):
        metas = {}
    notation = "\n".join(s for s in abc.splitlines() if not re.match(r"^\s*(?:%|[A-Za-z]:)", s))
    plain = re.sub(r'"[^"\n]*"', "", re.sub(r"%[^\n]*", "", notation))
    abc_checks = dict(
        headers=bool(re.search(r"(?m)^X:\s*\d+", abc)) and all(k in metas for k in ("bpm", "keyscale", "timesignature")),
        unit_length=bool(re.search(r"(?m)^L:\s*\d+/\d+", abc)),
        complete_measure=bool(completed_abc_prefix(abc)), notes=bool(re.search("[a-gA-G]", plain)),
        closed_bars=bool(re.search(r"\|(?:\||\]|:)?\s*$", plain)), quotes='"' not in plain,
        no_control_tags=not re.search(r"<(?:/?abc|/?think|\|).*?>", abc),
        no_truncation=not any(e["event"] == "warning" and "score" in e.get("message", "").lower() for e in events),
        ended=any(e["event"] == "stage_end" and e.get("stage") == "abc" and e.get("reason") == "stop" for e in events))
    return dict(plan_valid=all(plan_checks.values()), abc_valid=all(abc_checks.values()), plan_checks=plan_checks,
                abc_checks=abc_checks, abc_meta=metas, bar_count=plain.count("|"),
                language_missing=not bool(meta.get("language")))


def diversity(codes, stops, requested_duration):
    frames = expected_frames(requested_duration)
    if len(codes) != frames or any(not isinstance(n, Integral) or not 0 <= n < 32768 for n in codes):
        raise ValueError(f"Expected {frames} valid 15-bit music tokens")
    counts = Counter(codes)
    return dict(max_run=max(sum(1 for _ in g) for _, g in itertools.groupby(codes)),
                unique_codes=len(counts), entropy_bits=-sum(v / frames * math.log2(v / frames) for v in counts.values()),
                early_eos=len(stops))


def rejection(r):
    return [k for k, failed in (("plan", not r["plan_valid"]), ("abc", not r["abc_valid"]),
                                 ("retries", r["retries"] > 0), ("early_eos", r["early_eos"] > 0),
                                 ("max_run", r["max_run"] >= 16)) if failed]


def select(rows, vocal, tag="S_fast"):
    """One fixed four-take competition. If alignment fails, use PQ for the whole pool."""
    if tag not in ("S_fast", "S_pq"):
        raise ValueError(tag)
    if (sorted(r["k"] for r in rows) != [0, 1, 2, 3] or len({r["name"] for r in rows}) != 1
            or any(r["noise"] != "A" for r in rows)):
        raise ValueError("Expected one complete Noise A song")
    missing = bool(tag == "S_fast" and vocal and any(r.get("whisper_lyric_logp") is None for r in rows))
    if missing:
        warnings.warn("Forced alignment unavailable for at least one candidate. Using PQ only for all four.",
                      RuntimeWarning, stacklevel=2)
    details = []
    for r in rows:
        value = r["PQ"]
        if not math.isfinite(value):
            raise ValueError("Nonfinite PQ")
        item = {}
        if tag == "S_fast" and vocal and not missing:
            lp = r["whisper_lyric_logp"]
            if not math.isfinite(lp) or lp > 0:
                raise ValueError("Invalid reference likelihood")
            value += 0.25 * lp
            item["whisper_lyric_logp"] = lp
        rejected = rejection(r)
        severity = [len(rejected), int(not r["plan_valid"]) + int(not r["abc_valid"]),
                    r["early_eos"], r["retries"], max(0, r["max_run"] - 15)]
        details.append(dict(k=r["k"], PQ=r["PQ"], S_A=value, rejected=rejected, severity=severity, **item))
    best = min(details, key=lambda d: (d["severity"], -d["S_A"], d["k"]))
    return dict(k=best["k"], fallback=bool(best["rejected"]), eligible=sum(not d["rejected"] for d in details),
                alignment_fallback=missing, rank_inputs=details)
