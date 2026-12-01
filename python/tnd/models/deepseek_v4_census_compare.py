"""P0 of which regions of a
DeepSeek-V4 step did tensor parallelism divide, and which did it not.

Two censuses of the same step (`benchmarks/bench_v4_decode_kernel_census.py`
JSON), one at world 1 and one rank of world N, give one row per region:

    region | ms at TP=1 | ms at TP=N | ratio | verdict

``ratio = ms_N / ms_1``. A region TP divided N ways sits near ``1/N``; one it
replicated sits near 1; one above 1 got worse (a collective, padding, a kernel
that does not shrink with its share). The verdict is a word for that, with a
tolerance, so the table reads without arithmetic.

Torch-free: the JSON is plain dicts, so the table can be built and tested on
any host (`tests/test_v4_census_compare.py`).
"""
from __future__ import annotations

REGION_PREFIX = "[region] "


def region_ms(census: dict) -> dict[str, tuple[int, float]]:
    """``{region: (calls, ms)}`` from a census's kernel rows: the
    ``[region] ...`` entries (record_function spans on the GPU timeline, and the
    synthetic ``nccl`` row) plus ``total`` from ``device_cuda_ms``."""
    out: dict[str, tuple[int, float]] = {}
    for row in census.get("kernels", ()):
        name = row.get("kernel", "")
        if name.startswith(REGION_PREFIX):
            out[name[len(REGION_PREFIX):]] = (int(row.get("calls", 0)), float(row.get("cuda_ms", 0.0)))
    total = census.get("device_cuda_ms")
    if total is not None:
        out["total"] = (int(census.get("device_launches") or 0), float(total))
    return out


def verdict(ratio: float | None, world: int, tol: float = 0.25) -> str:
    """One word for a region's ratio at world ``world``."""
    if ratio is None:
        return "no TP=1 time"
    split = 1.0 / world
    if ratio <= split * (1.0 + tol):
        return "divided"
    if ratio < 1.0 - tol:
        return "partly divided"
    if ratio <= 1.0 + tol:
        return "replicated"
    return "worse under TP"


def compare(tp1: dict, tpn: dict, world: int, tol: float = 0.25) -> list[dict]:
    """One row per region present in either census, ``total`` last, the rest
    by TP=N ms descending."""
    a, b = region_ms(tp1), region_ms(tpn)
    names = (set(a) | set(b)) - {"total"}
    rows = []
    for name in names:
        c1, m1 = a.get(name, (0, 0.0))
        cn, mn = b.get(name, (0, 0.0))
        ratio = (mn / m1) if m1 > 0 else None
        rows.append({"region": name, "ms_tp1": round(m1, 3), "ms_tpn": round(mn, 3),
                     "calls_tp1": c1, "calls_tpn": cn,
                     "ratio": round(ratio, 3) if ratio is not None else None,
                     "verdict": verdict(ratio, world, tol)})
    rows.sort(key=lambda r: -r["ms_tpn"])
    if "total" in a or "total" in b:
        c1, m1 = a.get("total", (0, 0.0))
        cn, mn = b.get("total", (0, 0.0))
        ratio = (mn / m1) if m1 > 0 else None
        rows.append({"region": "total", "ms_tp1": round(m1, 3), "ms_tpn": round(mn, 3),
                     "calls_tp1": c1, "calls_tpn": cn,
                     "ratio": round(ratio, 3) if ratio is not None else None,
                     "verdict": verdict(ratio, world, tol)})
    return rows


def format_table(rows: list[dict], world: int) -> str:
    """A Markdown table of `compare`'s rows."""
    head = (f"| region | ms at TP=1 | ms at TP={world} | ratio | launches TP=1 / TP={world} | verdict |\n"
            "|---|---:|---:|---:|---:|---|")
    body = []
    for r in rows:
        ratio = "-" if r["ratio"] is None else f"{r['ratio']:.2f}"
        body.append(f"| {r['region']} | {r['ms_tp1']:.2f} | {r['ms_tpn']:.2f} | {ratio} | "
                    f"{r['calls_tp1']} / {r['calls_tpn']} | {r['verdict']} |")
    return "\n".join([head, *body])


def undivided_share(rows: list[dict], world: int) -> float | None:
    """Of the TP=N step, the share of ms in regions that were not divided
    (verdict other than "divided"), ``total`` excluded. None without a total."""
    total = next((r for r in rows if r["region"] == "total"), None)
    if total is None or total["ms_tpn"] <= 0:
        return None
    bad = sum(r["ms_tpn"] for r in rows if r["region"] != "total" and r["verdict"] != "divided")
    return bad / total["ms_tpn"]
