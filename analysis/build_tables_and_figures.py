#!/usr/bin/env python3
"""Rebuild the paper's generated tables and figures from the snapshots in analysis/data/.

Usage: python3 analysis/build_tables_and_figures.py

The script writes table bodies (build/tables/) and vector figures (build/figures/).
It stops with an error when a snapshot contradicts a statement the paper relies on.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
DATA, TABLES, FIGURES = ROOT / "analysis" / "data", ROOT / "build/tables", ROOT / "build/figures"
WORK = ROOT / "build"
SETS = (("b1", "1"), ("b2", "2"))
INK, KEPT, FRESH, GREY, SETTLED = "#17212B", "#D55E00", "#0072B2", "#6B7B88", "#5B2C82"

NAMES = {
    "HRM": "HRM", "GAR": "TRM GAR", "gaoxin": "TRM gaoxin492", "jgalego": "TRM jgalego",
    "released_eqr_noise0.5": "EqR, authors' release", "released_eqr_noise0.01": r"\quad same, $\sigma=0.01$",
    **{f"{k}_seed{j}": f"{v} {j}" for k, v in (("trm", "ICS-TRM"), ("gram", "GRAM"), ("eqr", "ICS-EqR"), ("attractor", "Attractor")) for j in range(3)},
    **{f"eqr{j}": f"EqR {j}" for j in (2077, 2177, 2277)},
}
TEN = ["HRM"] + [f"{k}_seed{j}" for k in ("trm", "gram", "eqr") for j in range(3)]
PUBLIC_TRM = ["GAR", "gaoxin", "jgalego"]
SEEDS = ["eqr2077", "eqr2177", "eqr2277"]
ATTRACTORS = [f"attractor_seed{j}" for j in range(3)]
CASES = [  # name, checkpoints, how the paper lists them, advice
    ("Immediate checks", ATTRACTORS, r"Attractor ($\times 3$)", "Check from update 1"),
    ("Delayed checks", SEEDS, "EqR 2077, 2177, 2277", "Check from update 3"),
    ("Partial recovery", ["released_eqr_noise0.5"], "EqR, authors' release", "Restart"),
    ("Persistent deficit", TEN + PUBLIC_TRM, r"HRM, all six TRMs, three GRAMs and three ICS-EqRs", "Start afresh"),
]
MARGIN = 2.0  # points; the four cases are the same for any margin between 1.3 and 4.3
MAZE_HARD = [f"{k}_seed{j}" for k in ("trm", "eqr") for j in range(3)]
STOCHASTIC = [c for _, cs, _, _ in CASES for c in cs if c not in ["HRM", *PUBLIC_TRM, "trm_seed0", "trm_seed1", "trm_seed2"]]
LOG: list[str] = []


def read(name: str) -> list[dict[str, str]]:
    with (DATA / name).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def one(x: float) -> str:
    """One decimal; a value that is not exactly 100 never prints as 100."""
    if x == 100.0:
        return "100"
    text = f"{x:.1f}"
    assert text != "100.0", x
    return text


def two(x: float) -> str:
    text = f"{x:.2f}"
    return "100" if x == 100.0 else text


def span(values, fmt=one) -> str:
    lo, hi = fmt(min(values)), fmt(max(values))
    return lo if lo == hi else f"{lo}--{hi}"


def signed(x: float, digits: int = 2) -> str:
    text = f"{x:+.{digits}f}"
    return text[1:] if float(text) == 0 else text


def gap(d: float, lo: float, hi: float, digits: int = 2) -> str:
    return f"${signed(d, digits)}\\,[{signed(lo, digits)},\\,{signed(hi, digits)}]$"


def of(part: int, whole: int) -> str:
    return f"{part:,} / {whole:,}"


def write(name: str, head: list[str], body: list[str], foot: str = r"\bottomrule\end{tabular*}") -> None:
    text = "\n".join(["% Written by analysis/build_tables_and_figures.py; do not edit by hand.", *head, *body, foot, ""])
    (TABLES / name).write_text(text, encoding="utf-8")
    LOG.append(f"{name}: {len(body)} rows")


def star(cols: str, width: str = r"\linewidth") -> str:
    return rf"\begin{{tabular*}}{{{width}}}{{@{{\extracolsep{{\fill}}}}{cols}@{{}}}}\toprule"


class Data:
    def __init__(self) -> None:
        key = lambda r: (r["checkpoint"], r["batch"])
        self.first = {(*key(r), r["start"], int(r["m"])): (float(r["accuracy_pct"]), float(r["mean_updates"])) for r in read("first_check.csv")}
        self.units = {key(r): (int(r["puzzles"]), int(r["runs"])) for r in read("first_check.csv")}
        self.gaps = {(*key(r), int(r["m"]), r["reference"]): [float(r[k]) for k in ("delta_pp", "low95_pp", "high95_pp", "updates_delta", "updates_low95", "updates_high95")]
                     for r in read("first_check_gaps.csv")}
        self.approval = {(*key(r), r["arm"]): r for r in read("first_approval.csv")}
        self.update = {(*key(r), int(r["update"])): (int(r["approved"]), int(r["wrong"])) for r in read("approval_by_update.csv")}
        self.rules = {(*key(r), r["start"], r["rule"]): (float(r["accuracy_pct"]), float(r["mean_updates"])) for r in read("stopping_rules.csv")}
        self.same = {key(r): r for r in read("same_grid.csv")}
        self.verdict = [r for r in read("verdict-check.csv") if r["checkpoint"] != "ALL"]
        self.v = {(*key(r), r["arm"]): r for r in self.verdict}
        self.runs = {key(r): r for r in read("trajectory-check.csv")}
        self.compare = {(*key(r), r["policy"], r["reference"]): r for f in ("external_comparisons.csv", "precheck_comparisons.csv") for r in read(f) if r["outcome"] == "correct"}
        self.retry = {(*key(r), r["path"]): r for f in ("external_retry.csv", "precheck_retry.csv") for r in read(f)}
        self.choose = {(*key(r), r["path"]): r for f in ("external_selection.csv", "precheck_selection.csv") for r in read(f)}
        self.board32 = {key(r): float(r["board32_correct_pct"]) for f in ("external_first.csv", "precheck_first.csv") for r in read(f) if r["arm"] == "fresh"}
        self.reach = {(*key(r), r["arm"]): float(r["any_correct32_pct"]) for f in ("external_first.csv", "precheck_first.csv") for r in read(f)}
        self.temporal = {(r["name"], r["batch"]): r for r in read("temporal.csv")}
        self.maze = {(r["weight"], r["edit"], r["unit"], int(r["m"])): r for r in read("maze19_summary.csv")}
        twenty = lambda name: [r for r in read(name) if r["checkpoint"] != "released_eqr_noise0.01"]
        self.settled = {(r["task"], r["checkpoint"], r["setting"]): r for r in read("settled.csv")}
        self.state = {(r["task"], r["checkpoint"]): r for r in twenty("same_state.csv")}
        self.whole = {r["checkpoint"]: r for r in read("whole_puzzle.csv")}
        self.hard = {(r["checkpoint"], r["wall"], int(r["m"])): r for r in read("maze_hard.csv")}
        self.share = {(r["task"], r["checkpoint"], r["batch"]): r for r in twenty("old_answer_share.csv")}
        self.invalid = {(*key(r), r["arm"]): r for r in twenty("invalid_settled.csv")}

    def rejected(self, ck: str, b: str, arm: str) -> tuple[int, int]:
        r = self.v[ck, b, arm]
        wrong = int(r["wrong"])
        return wrong - int(r["valid_wrong_approved"]) - int(r["invalid_approved"]), wrong


def cells(checkpoints):
    return [(c, b) for c in checkpoints for b, _ in SETS]


def check_cases(d: Data) -> None:
    """The four cases, recomputed on each set alone, for a range of margins, and with the same first read for both starts."""
    def smallest(ck, sets, margin, same_read=False):
        ref = lambda b, m: d.first[ck, b, "fresh", m if same_read else 1][0]
        return min((m for m in range(1, 17) if all(d.first[ck, b, "retained", m][0] >= ref(b, m) - margin for b in sets)), default=None)

    def label(ck, sets, margin, same_read=False):
        m = smallest(ck, sets, margin, same_read)
        if m:
            return 0 if m == 1 else 1
        return 2 if min(d.reach[ck, b, "warm"] for b in sets) > 90 else 3

    members = [(i, ck) for i, (_, cks, _, _) in enumerate(CASES) for ck in cks]
    for i, ck in members:
        for sets in (("b1", "b2"), ("b1",), ("b2",)):
            assert label(ck, sets, MARGIN) == i, (ck, sets)
    assert {ck: smallest(ck, ("b1", "b2"), MARGIN) for ck in ATTRACTORS + SEEDS} == {**{ck: 1 for ck in ATTRACTORS}, "eqr2077": 3, "eqr2177": 3, "eqr2277": 2}
    for same_read, name in ((False, "fresh start read from update 1"), (True, "both starts read from the same update")):
        good = [k for k in range(0, 800) if all(label(ck, ("b1", "b2"), k / 100, same_read) == i for i, ck in members)]
        assert good == list(range(good[0], good[-1] + 1)) and good[0] / 100 < MARGIN < good[-1] / 100
        LOG.append(f"four cases, {name}: unchanged for margins {good[0] / 100:.2f} to {good[-1] / 100:.2f} points")



def table_cases(d: Data) -> None:
    body = []
    for name, cks, listed, advice in CASES:
        before = [100 * a / w for a, w in (d.rejected(c, b, "old_all") for c, b in cells(cks))]
        after = [100 * a / w for a, w in (d.rejected(c, b, "warm") for c, b in cells(cks))]
        acc = [span([d.first[c, b, "retained", m][0] for c, b in cells(cks)]) for m in (1, 3, 16)]
        fresh = span([d.first[c, b, "fresh", 1][0] for c, b in cells(cks)])
        body.append(f"\\textbf{{{name}}} & {listed} & {span(before)} & {span(after)} & " + " & ".join(acc) + f" & {fresh} \\\\")
        body.append(r"\addlinespace[2pt]")
    write("table_cases.tex", [
        star(r">{\raggedright\arraybackslash}p{1.05in}>{\raggedright\arraybackslash}p{1.58in}cccccc", r"\textwidth"),
        r"& & \multicolumn{2}{c}{Wrong grids rejected} & \multicolumn{3}{c}{State kept, accuracy (\%)} & \\",
        r"& & \multicolumn{2}{c}{at update 16 (\%)} & \multicolumn{3}{c}{by first allowed check} & Fresh \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}",
        r"Pattern & Checkpoints & original & edited & $m=1$ & $m=3$ & $m=16$ & start (\%) \\\midrule",
    ], body[:-1])


def table_errors(d: Data) -> None:
    def total(rows):
        s = lambda k: sum(int(r[k]) for r in rows)
        return f"{s('runs'):,} & {of(s('invalid_approved'), s('invalid'))} & {of(s('valid_wrong_approved'), s('valid_wrong'))}"

    arm = lambda a, cks=None: [r for r in d.verdict if r["arm"] == a and (cks is None or r["checkpoint"] in cks)]
    body = [
        r"\multicolumn{4}{@{}l}{\emph{From scratch}}\\",
        rf"\quad Original puzzles & {total(arm('old_all'))} \\",
        rf"\quad Edited puzzles & {total(arm('fresh_all'))} \\",
        r"\addlinespace[2pt]\multicolumn{4}{@{}l}{\emph{Edited puzzles, state kept}}\\",
    ]
    for name, cks, _, _ in reversed(CASES):
        body.append(rf"\quad {name} & {total(arm('warm', cks))} \\")
    write("table_errors.tex", [star("lrrr"), r"& & Invalid & Clue conflicts \\", r"& Runs & grids & on valid grids \\\midrule"], body)


def table_perfect(d: Data) -> None:
    perfect = [c for _, cks, _, _ in CASES for c in cks if all(int(d.v[c, b, "old_all"]["errors"]) == 0 for b, _ in SETS)]
    order = ATTRACTORS + ["eqr2177", "eqr2277", "trm_seed1", "eqr_seed2", "GAR"]
    assert perfect == [c for _, cks, _, _ in CASES for c in cks if c in order] and len(perfect) == 8
    assert sum(int(d.v[c, b, "old_all"]["runs"]) for c, b in cells(perfect)) == 33600
    body = []
    for i, ck in enumerate(order):
        rejected, wrong = (sum(x) for x in zip(*(d.rejected(ck, b, "old_all") for b, _ in SETS)))
        assert rejected == wrong
        acc = [span([d.first[ck, b, start, m][0] for b, _ in SETS]) for start, m in (("retained", 1), ("retained", 3), ("fresh", 1))]
        body.append((r"\addlinespace[2pt]" if i in (3, 5) else "") + f"{NAMES[ck]} & {of(rejected, wrong)} & " + " & ".join(acc) + r" \\")
    write("table_perfect.tex", [
        star("lrrrr"),
        r"& Standard test: & \multicolumn{3}{c}{Accuracy after the edit (\%)} \\",
        r"\cmidrule(l){3-5}",
        r"& rejected / wrong & from 1 & from 3 & fresh \\\midrule",
    ], body)


def table_timing(d: Data) -> None:
    body = []
    for ck in SEEDS:
        for b, s in SETS:
            share = [100 * a / w for a, w in (d.update[ck, b, u] for u in (1, 2, 3))]
            a, w = d.update[ck, b, 16]
            assert (w - a, w) == d.rejected(ck, b, "warm")
            r = d.temporal[ck, b]
            body.append(f"{NAMES[ck] if s == '1' else ''} & {s} & " + " & ".join(one(x) for x in share)
                        + f" & {w - a}/{w} & {two(float(r['warm_verdict']))} & {one(float(r['warm_fixed']))} \\\\")
    write("table_timing.tex", [
        star("lcrrrrrr"),
        r"& & \multicolumn{3}{c}{Approved at} & \multicolumn{3}{c}{At update 16} \\",
        r"& & \multicolumn{3}{c}{update (\%)} & wrong & verdict & approve \\",
        r"\cmidrule(lr){3-5}\cmidrule(l){6-8}",
        r"Checkpoint & Set & 1 & 2 & 3 & rejected & acc. & all \\\midrule",
    ], body)


def table_remedies(d: Data) -> None:
    """Accuracy and mean updates of every rule in every case."""
    rule = lambda start, name: lambda c, b: d.rules[c, b, start, name]
    rows = [
        ("State kept, one run", None),
        ("First positive score", lambda c, b: d.first[c, b, "retained", 1]),
        ("First positive score from update 3", lambda c, b: d.first[c, b, "retained", 3]),
        ("Two positive scores in a row", rule("retained", "two_positives_in_a_row")),
        ("Positive score, clues match", rule("retained", "positive_and_clues_match")),
        ("Exact check of all constraints", rule("retained", "all_constraints_hold")),
        ("Old run and one fresh start", None),
        ("First run to stop wins", rule("both", "race")),
        ("Retry without approval", lambda c, b: tuple(float(d.retry[c, b, "warm_fresh"][k]) for k in ("final_correct_pct", "mean_steps"))),
        ("Pick the higher last score", lambda c, b: (float(d.choose[c, b, "warm_fresh"]["correct_pct"]), 32.0)),
        ("Old run discarded, one fresh start", None),
        ("First positive score", lambda c, b: d.first[c, b, "fresh", 1]),
        ("Always 32 updates", lambda c, b: (d.board32[c, b], 32.0)),
    ]
    body, bold = [], {}
    for i, (label, value) in enumerate(rows):
        if value is None:
            body.append((r"\addlinespace[2pt]" if i else "") + rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{label}}}}}\\")
            continue
        out = []
        for name, cks, _, _ in CASES:
            v = {(c, b): value(c, b) for c, b in cells(cks)}
            keeps_up = all(acc >= d.first[c, b, "fresh", 1][0] - MARGIN for (c, b), (acc, _) in v.items())
            bold[i, name] = keeps_up
            text = span([acc for acc, _ in v.values()])
            out.append((rf"\textbf{{{text}}}" if keeps_up else text) + f" ({span([cost for _, cost in v.values()])})".replace("32.0", "32"))
        body.append(rf"\quad {label} & " + " & ".join(out) + r" \\")
    last = CASES[3][0]
    assert [i for (i, name), k in bold.items() if name == last and k] == [11, 12]
    write("table_remedies.tex", [
        star("lcccc", r"\textwidth"),
        " & " + " & ".join(name for name, *_ in CASES) + r" \\\midrule",
    ], body)


def settled_rows(d: Data, task: str, setting: str) -> list[dict[str, str]]:
    return [r for (t, _, s), r in d.settled.items() if (t, s) == (task, setting)]


def table_settled(d: Data) -> None:
    body = []
    for task, count, lines in (("Sudoku", 20, (("standard", "Standard test"), ("fresh", "Edited, fresh"), ("edited", "Edited, kept"))), ("Maze-Hard", 6, (("standard", "Standard test"), ("edited", "Passage blocked")))):
        body.append((r"\addlinespace[2pt]" if body else "") + rf"\multicolumn{{4}}{{@{{}}l}}{{\emph{{{task}, {count} checkpoints}}}}\\")
        for setting, label in lines:
            if setting=="fresh":
                rows=read("paired_approvals.csv")
                assert len(rows)==40 and sum(int(r["eligible"]) for r in rows)==64747
                v=[sum(int(r["fresh_wrong_"+k]) for r in rows) for k in ("settled","settled_approved","changing","changing_approved")]
                assert v==[54,50,3330,6]
                body.append(rf"\quad {label} & {v[0]+v[2]:,} & {of(v[1],v[0])} & {of(v[3],v[2])} \\")
                continue
            rows = settled_rows(d, task, setting)
            assert len(rows) == count
            n = lambda k: sum(int(r[k]) for r in rows)
            assert n("wrong_settled") + n("wrong_changing") == n("wrong")
            body.append(rf"\quad {label} & {n('wrong'):,} & {of(n('wrong_settled_approved'), n('wrong_settled'))} & {of(n('wrong_changing_approved'), n('wrong_changing'))} \\")
    write("table_settled.tex", [star("lrrr"), r"& Wrong & \multicolumn{2}{c}{Approved / seen} \\", r"\cmidrule(l){3-4}", r"& answers & settled & still changing \\\midrule"], body)


def table_maze_hard(d: Data) -> None:
    body = []
    pair = lambda r: f"{one(float(r['kept']))} / {one(float(r['fresh']))}"
    for i, ck in enumerate(MAZE_HARD):
        on, late, off = (d.hard[ck, w, m] for w, m in (("on", 1), ("on", 5), ("off", 1)))
        saved = 100 * (1 - float(off["kept_updates"]) / float(off["fresh_updates"]))
        body.append((r"\addlinespace[2pt]" if i == 3 else "") + f"{NAMES[ck]} & {one(float(on['unchanged_first_positive']))} & {pair(on)} & {pair(late)} & {pair(off)} & {saved:.0f}\\% \\\\")
    write("table_maze_hard.tex", [
        star("lrrrrr"),
        r"& No & \multicolumn{2}{c}{Wall on the route} & \multicolumn{2}{c}{Wall off it} \\",
        r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
        r"Checkpoint & wall & from 1 & from 5 & from 1 & saved \\\midrule",
    ], body)


MAZES = [("W1", "W1", "pair"), ("W2", "W2", "pair"), ("P255978143", "W3", "layout"), ("P397591202", "W4", "layout"), ("P675253882", "W5", "layout"), ("P582416338", "W6", "layout")]


def table_maze(d: Data) -> None:
    body = []
    for w, label, unit in MAZES:
        a, r = d.maze[w, "near_10", unit, 1], d.maze[w, "near_10", unit, 5]
        assert float(r["acc_diff_lo"]) > -5 and float(r["rounds_diff_hi"]) < 0, w
        saved = 100 * (1 - float(r["rounds_R"]) / float(r["rounds_F"]))
        lo, hi = (f"{float(r[k]):.1f}" for k in ("acc_diff_lo", "acc_diff_hi"))
        body.append(f"{label} & {r['screen']} & ${signed(float(a['acc_diff']), 1)}$ & ${signed(float(r['acc_diff']), 1)}\\,[{lo},\\,{hi}]$ & "
                    f"{float(r['rounds_R']):.2f} / {float(r['rounds_F']):.2f} & {saved:.0f}\\% \\\\")
        if label == "W2":
            body.append(r"\midrule")
    write("table_maze.tex", [
        star("lrrrrr"),
        r"& Solved & \multicolumn{2}{c}{Accuracy gap (points)} & \multicolumn{2}{c}{Updates, read from 5} \\",
        r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
        r"& of 96 & from 1 & from 5 [95\%] & kept / fresh & saved \\\midrule",
    ], body)



def app_delay(d: Data) -> None:
    body = []
    for i, (name, cks, _, _) in enumerate(CASES):
        body.append((r"\addlinespace[3pt]" if i else "") + rf"\multicolumn{{13}}{{@{{}}l}}{{\emph{{{name}}}}}\\")
        for ck in cks + (["released_eqr_noise0.01"] if ck_is_release(cks) else []):
            for b, s in SETS:
                puzzles, runs = d.units[ck, b]
                rej = of(*d.rejected(ck, b, "old_all")) if (ck, b, "old_all") in d.v else "---"
                acc = [two(d.first[ck, b, "retained", m][0]) for m in (1, 2, 3, 5, 16)]
                cost = [f"{d.first[ck, b, 'retained', m][1]:.2f}" for m in (1, 3)]
                f, fc = d.first[ck, b, "fresh", 1]
                body.append(f"{NAMES[ck] if s == '1' else ''} & {s} & {puzzles:,} ({runs:,}) & {rej} & " + " & ".join(acc)
                            + f" & {two(d.reach[ck, b, 'warm'])} & {two(f)} & {cost[0]} / {cost[1]} & {fc:.2f} \\\\")
    write("app_delay.tex", [
        star("lcrrrrrrrrrrr"),
        r"& & Puzzles & Standard test: & \multicolumn{5}{c}{State kept, score first read at update} & Right at & Fresh & \multicolumn{2}{c}{Mean updates} \\",
        r"\cmidrule(lr){5-9}\cmidrule(l){12-13}",
        r"Checkpoint & Set & (runs) & rejected / wrong & 1 & 2 & 3 & 5 & 16 & any of 32 & start & kept, 1 / 3 & fresh \\\midrule",
    ], body)


def ck_is_release(cks) -> bool:
    return cks == ["released_eqr_noise0.5"]


def app_delay_gaps(d: Data) -> None:
    body = []
    for ck in SEEDS + ["released_eqr_noise0.5"]:
        for b, s in SETS:
            row = []
            for m, ref in ((2, "fresh_from_1"), (3, "fresh_from_1"), (3, "fresh_from_m")):
                g = d.gaps[ck, b, m, ref]
                row += [gap(*g[:3]), gap(*g[3:])]
            body.append(f"{NAMES[ck] if s == '1' else ''} & {s} & " + " & ".join(row) + r" \\")
        if ck == SEEDS[-1]:
            body.append(r"\addlinespace[3pt]")
    inside = [d.gaps[ck, b, 3, "fresh_from_m"] for ck, b in cells(SEEDS)]
    assert sum(lo <= 0 <= hi for _, lo, hi, *_ in inside) == 5
    write("app_delay_gaps.tex", [
        r"\begin{tabular}{@{}lcrrrrrr@{}}\toprule",
        r"& & \multicolumn{2}{c}{Kept from 2 minus fresh from 1} & \multicolumn{2}{c}{Kept from 3 minus fresh from 1} & \multicolumn{2}{c}{Both from 3} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}",
        r"Checkpoint & Set & accuracy & updates & accuracy & updates & accuracy & updates \\\midrule",
    ], body, r"\bottomrule\end{tabular}")


def app_first_wrong(d: Data) -> None:
    def row(label, s, cs):
        r = [d.approval[c, b, "edited_retained"] for c, b in cs]
        g = [d.same[c, b] for c, b in cs]
        n = lambda rows, k: sum(int(x[k]) for x in rows)
        o = [d.approval[c, b, "original_fresh"] for c, b in cs]
        return (f"{label} & {s} & {of(n(o, 'wrong'), n(o, 'approved'))} & {of(n(r, 'wrong'), n(r, 'approved'))} & {n(r, 'wrong_at_1'):,} & {n(r, 'old_grid'):,} & "
                f"{n(r, 'old_plus_clue'):,} & {n(r, 'other'):,} & {of(n(g, 'old_at_1_approved'), n(g, 'old_at_1'))} & {n(g, 'old_at_1_and_2'):,} & {n(g, 'of_these_approved_at_1'):,} & {n(g, 'of_these_approved_at_2'):,} \\\\")

    body = []
    for name, cks, _, _ in CASES[:3]:
        for ck in cks:
            body += [row(NAMES[ck] if s == "1" else "", s, [(ck, b)]) for b, s in SETS]
        body.append(r"\addlinespace[3pt]")
    body.append(row("The other 13", "both", cells(CASES[3][1])))
    write("app_first_wrong.tex", [
        star("lcrrrrrrrrrr"),
        r"& & Original & \multicolumn{5}{c}{Edited puzzles, state kept} & Old grid at 1 & \multicolumn{3}{c}{Old grid at 1 and 2} \\",
        r"\cmidrule(lr){3-3}\cmidrule(lr){4-8}\cmidrule(lr){9-9}\cmidrule(l){10-12}",
        r"& & wrong / first & wrong / first & at & old & old grid & & approved / & & approved & approved \\",
        r"Checkpoint & Set & approvals & approvals & update 1 & grid & + new clue & other & returned & runs & at 1 & at 2 \\\midrule",
    ], body)


def app_rules(d: Data) -> None:
    rules = ("first_positive", "two_positives_in_a_row", "positive_and_clues_match", "positive_and_rule_valid", "all_constraints_hold")

    def row(label, cs):
        out = []
        for rule in rules:
            v = [d.rules[c, b, "retained", rule] for c, b in cs]
            out.append(f"{span([x[0] for x in v])} ({span([x[1] for x in v])})")
        return f"{label} & " + " & ".join(out) + r" \\"

    body = []
    for name, cks, _, _ in CASES:
        body.append(row(name, cells(cks)))
        if cks is SEEDS:
            body += [row(rf"\quad {NAMES[ck]}", cells([ck])) for ck in SEEDS]
    write("app_rules.tex", [
        star("lccccc"),
        r"& First positive & Two positive scores & Positive score, & Positive score, & All constraints hold, \\",
        r"State kept & score & in a row & clues match & valid board & score ignored \\\midrule",
    ], body)


def app_restart(d: Data) -> None:
    body = []
    for i, (name, cks, _, _) in enumerate(CASES):
        body.append((r"\addlinespace[3pt]" if i else "") + rf"\multicolumn{{9}}{{@{{}}l}}{{\emph{{{name}}}}}\\")
        for ck in cks:
            for b, s in SETS:
                r, p = d.retry[ck, b, "warm_fresh"], d.choose[ck, b, "warm_fresh"]
                with_cost = lambda x: f"{one(float(x['final_correct_pct']))} ({float(x['mean_steps']):.2f})"
                twice = (with_cost(d.retry[ck, b, "fresh_fresh"]), one(float(d.choose[ck, b, "fresh_fresh"]["correct_pct"]))) if ck in STOCHASTIC else ("---", "---")
                race, cost = d.rules[ck, b, "both", "race"]
                f16 = float(d.runs[ck, b]["fresh_fixed16_pct"])
                assert math.isclose(f16, d.first[ck, b, "fresh", 16][0], abs_tol=1e-6)
                body.append(f"{NAMES[ck] if s == '1' else ''} & {s} & {one(race)} ({cost:.2f}) & {with_cost(r)} & {one(float(p['correct_pct']))} & "
                            f"{one(f16)} & {twice[0]} & {twice[1]} & {one(d.board32[ck, b])} \\\\")
    write("app_restart.tex", [
        star("lcccccccc"),
        r"& & \multicolumn{3}{c}{Old run stays in play} & \multicolumn{4}{c}{Fresh runs only} \\",
        r"\cmidrule(lr){3-5}\cmidrule(l){6-9}",
        r"Checkpoint & Set & race & retry & pick by score & 16 updates & 16 + retry & best of two by score & 32 updates \\\midrule",
    ], body)


def app_gaps(d: Data) -> None:
    body = []
    for i, (name, cks, _, _) in enumerate(CASES):
        body.append((r"\addlinespace[3pt]" if i else "") + rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{{name}}}}}\\")
        for ck in cks:
            for b, s in SETS:
                def g(policy, reference):
                    r = d.compare.get((ck, b, policy, reference)) if ck in STOCHASTIC or not reference.startswith("fresh_fresh") else None
                    return gap(float(r["delta_pp"]), float(r["low95_pp"]), float(r["high95_pp"])) if r else "---"
                body.append(f"{NAMES[ck] if s == '1' else ''} & {s} & {g('warm_first', 'fresh_first')} & {g('warm_board16', 'fresh_board16')} & {g('warm_fresh_retry', 'fresh_gate16')} & "
                            f"{g('warm_fresh_retry', 'fresh_fresh_retry')} & {g('warm_fresh_rank', 'fresh_board32')} & {g('warm_fresh_rank', 'fresh_fresh_rank')} \\\\")
    bounds = lambda cks, policy, reference: [(float(r["low95_pp"]), float(r["high95_pp"])) for r in (d.compare[ck, b, policy, reference] for ck, b in cells(cks))]
    zero = lambda x: sum(lo <= 0 <= hi for lo, hi in x)
    assert zero(bounds(SEEDS, "warm_fresh_retry", "fresh_fresh_retry")) == 6 and zero(bounds(SEEDS, "warm_fresh_rank", "fresh_fresh_rank")) == 3
    assert all(hi < 0 for _, hi in bounds(CASES[3][1], "warm_fresh_rank", "fresh_board32")) and len(bounds(CASES[3][1], "warm_fresh_rank", "fresh_board32")) == 26
    write("app_gaps.tex", [
        r"\begin{tabular}{@{}lcrrrrrr@{}}\toprule",
        r"& & First positive & Update 16 & Retry minus & Retry minus fresh & Pick by score minus & Pick by score minus \\",
        r"Checkpoint & Set & score & & 16 fresh updates & with the same retry & 32 fresh updates & best of two fresh runs \\\midrule",
    ], body, r"\bottomrule\end{tabular}")


def app_same_run(d: Data) -> None:
    body = []
    spec = [(c, NAMES[c]) for c in PUBLIC_TRM + SEEDS] + [("ics_trm0", "ICS-TRM 0, rerun"), ("release_eqr", r"EqR, authors' release, rerun ($\sigma=0.01$)")]
    for i, (ck, label) in enumerate(spec):
        if i in (3, 6):
            body.append(r"\addlinespace[3pt]")
        for b, s in SETS:
            r = d.temporal[ck, b]
            assert int(r["warm_early_right_then_wrong16"]) == 0
            first, last = float(r["warm_policy"]), float(r["warm_fixed"])
            body.append(f"{label if s == '1' else ''} & {s} & {one(first)} & {one(last)} & {two(float(r['warm_verdict']))} & ${signed(last - first)}$ & "
                        f"{int(r['warm_early_stale_then_right16']):,} / {int(r['warm_early_other_wrong_then_right16']):,} & {float(r['warm_extra_steps_to16']):.2f} & "
                        f"{gap(float(r['late_gain_difference_pp']), float(r['low']), float(r['high']))} \\\\")
    write("app_same_run.tex", [
        star("lcrrrrrrr"),
        r"& & First & Update & Verdict acc. & Gain & Early error, right at 16 & Updates & Gain minus \\",
        r"Checkpoint & Set & positive & 16 & at 16 & & old grid / other & added & fresh start's gain \\\midrule",
    ], body)


def app_errors_by_panel(d: Data) -> None:
    rows = {}
    for r in d.verdict:
        ck = r["checkpoint"]
        group = "TRM" if ck in PUBLIC_TRM else "EqR" if ck in SEEDS else "first"
        key = (r["panel"], r["arm"], group if r["arm"] == "warm" else "all")
        rows.setdefault(key, []).append(r)

    def cell(rs):
        s = lambda k: sum(int(r[k]) for r in rs)
        return f"{s('runs'):,} & {of(s('invalid_approved'), s('invalid'))} & {of(s('valid_wrong_approved'), s('valid_wrong'))}"

    body = [
        r"\multicolumn{4}{@{}l}{\emph{First 14 checkpoints}}\\",
        rf"\quad Original puzzles, from scratch & {cell(rows['history', 'old_all', 'all'])} \\",
        rf"\quad Edited puzzles, from scratch & {cell(rows['history', 'fresh_all', 'all'])} \\",
        rf"\quad Edited puzzles, fresh start, matched to the row below & {cell(rows['history', 'fresh', 'all'])} \\",
        rf"\quad Edited puzzles, state kept & {cell(rows['history', 'warm', 'first'])} \\",
        r"\addlinespace[3pt]\multicolumn{4}{@{}l}{\emph{Six checkpoints added later}}\\",
        rf"\quad Original puzzles, from scratch & {cell(rows['external', 'old_all', 'all'])} \\",
        rf"\quad Edited puzzles, from scratch & {cell(rows['external', 'fresh_all', 'all'])} \\",
        rf"\quad Edited puzzles, fresh start, matched to the rows below & {cell(rows['external', 'fresh', 'all'])} \\",
        rf"\quad Edited puzzles, state kept, TRM ($\times 3$) & {cell(rows['external', 'warm', 'TRM'])} \\",
        rf"\quad Edited puzzles, state kept, EqR ($\times 3$) & {cell(rows['external', 'warm', 'EqR'])} \\",
    ]
    write("app_errors_by_panel.tex", [star("lrrr"), r"& Runs & Invalid grids & Wrong-problem answers \\\midrule"], body)


def app_gar(d: Data) -> None:
    rows = {(r["batch"], r["arm"]): r for r in read("external_gar_nonnegative.csv")}
    arms = [("old_all", "Original puzzles, from scratch"), ("fresh_all", "Edited puzzles, from scratch"),
            ("fresh", "Edited puzzles, fresh start, matched"), ("warm", "Edited puzzles, state kept")]
    body = []
    for b, s in SETS:
        for i, (arm, label) in enumerate(arms):
            r = rows[b, arm]
            body.append((r"\addlinespace[3pt]" if s == "2" and i == 0 else "") + f"{s if i == 0 else ''} & {label} & {int(r['runs']):,} & {two(float(r['board_correct_pct']))} & "
                        f"{two(float(r['coverage_pct']))} & {of(int(r['wrong_rejected']), int(r['wrong']))} & {of(int(r['valid_wrong_approved']), int(r['valid_wrong']))} \\\\")
    write("app_gar.tex", [star("clrrrrr"), r"& & & Right & Approved & Wrong grids & Wrong-problem answers \\",
                          r"Set & Puzzles and start & Runs & (\%) & (\%) & rejected / seen & approved / seen \\\midrule"], body)


def app_device(d: Data) -> None:
    label = {"ics_trm0": "ICS-TRM 0", "release_eqr": r"EqR, authors' release ($\sigma=0.01$)"}
    body = []
    for i, r in enumerate(read("external_bridge.csv")):
        f = lambda k: float(r[k])
        body.append((r"\addlinespace[3pt]" if i == 2 else "") + f"{label[r['checkpoint']] if r['batch'] == 'b1' else ''} & {r['batch'][1]} & "
                    f"{of(int(r['local_runs']), int(r['archive_runs']))} & {int(r['both_runs']):,} & {int(r['first_stop_changed_all']):,} & "
                    f"{f('warm_local_common_correct_pct'):.2f} / {f('warm_archive_common_correct_pct'):.2f} & {f('fresh_local_common_correct_pct'):.2f} / {f('fresh_archive_common_correct_pct'):.2f} & "
                    f"${signed(f('local_common_gap_pp'))}$ / ${signed(f('archive_common_gap_pp'))}$ \\\\")
    write("app_device.tex", [star("lcrrrrrr"), r"& & Eligible runs & In both & First stop & State kept & Fresh start & Gap \\",
                             r"Checkpoint & Set & MPS / CUDA & & differs & MPS / CUDA & MPS / CUDA & MPS / CUDA \\\midrule"], body)


def app_assets(d: Data) -> None:
    order = [("TRM-MLP-Sudoku-Extreme.pt", "GAR"), ("step_16275", "gaoxin"), ("model.safetensors", "jgalego"), *((f"seed{j}/train_state_step50000.pth", f"eqr{j}") for j in (2077, 2177, 2277))]
    rows = {r["name"]: r for r in read("external_artifacts.csv") if r["checked_against"] == "LFS"}
    assert len(rows) == 6 and sum(int(r["bytes"]) for r in rows.values()) == 761107526
    tt = lambda x: r"\texttt{" + x.replace("_", r"\_") + "}"
    cal = {r["checkpoint"]:r for r in read("calibration_of_added_checkpoints.csv")}
    body = []
    for n,ck in order:
        r=rows[n]
        val=cal[ck]
        assert abs(float(val["accuracy_pct"])-100*int(val["right_at_16"])/int(val["puzzles"])) < 0.000051
        body.append(rf"{NAMES[ck]} & {tt(r['repo'])} & {tt(r['revision'][:12])} & {tt(r['sha256'][:12])} \\")
    write("app_assets.tex", [star("llll"),r"Checkpoint & Repository & Commit & SHA-256 prefix \\\midrule"],body)
    body=[]
    for n,ck in order:
        v=cal[ck]
        body.append(rf"{NAMES[ck]} & {tt(n)} & {int(v['right_at_16'])} & {float(v['accuracy_pct']):.2f} & {float(v['reported_pct']):.2f} & $ {float(v['difference']):+.2f}$ \\")
    write("app_calibration.tex",[star("llrrrr"),r"Checkpoint & File & Solved & Measured & Reported & Difference \\\midrule"],body)


def app_pairs(d: Data) -> None:
    """Cross-start count table at update 16. Both verdicts use the same target."""
    runs = read("paired_approvals.csv")
    body=[]
    totals = np.zeros(9,dtype=int)
    for _,cks,_,_ in CASES:
        if body: body.append(r"\addlinespace[1.6pt]")
        for ck in cks:
            add=lambda k:sum(int(r[k]) for r in runs if r["checkpoint"]==ck)
            v=[add(k) for k in ("eligible","fresh_wrong_approved16","warm_wrong_approved16","both_wrong","both_wrong_approve16_11","both_wrong_approve16_10","both_wrong_approve16_01","both_wrong_approve16_00","same_wrong_approve16_11")]
            v[-1]+=add("same_wrong_approve16_00")
            assert not (add("same_wrong_approve16_01") or add("same_wrong_approve16_10"))
            assert sum(v[4:8])==v[3] and v[1]==v[4]+v[6]
            totals+=v
            body.append(NAMES[ck]+" & "+" & ".join(f"{x:,}" for x in v)+r" \\")
    assert totals.tolist()==[64747,56,35054,2567,56,1753,0,758,28]
    body.append(r"\midrule All runs & "+" & ".join(f"{x:,}" for x in totals)+r" \\")
    write("app_pairs.tex",[star("lrrrrrrrrr"),
        r" & & \multicolumn{2}{c}{False approvals} & \multicolumn{6}{c}{Both starts return an incorrect grid} \\",
        r"\cmidrule(lr){3-4}\cmidrule(l){5-10}",
        r"Checkpoint & Pairs & Fresh & Kept & Pairs & Both & Kept only & Fresh only & Neither & Same grid \\\midrule"],body)


EDITS = [("near_10", 1, "Goal ten cells in"), ("near_10", 5, "Goal ten cells in"), ("far_10", 5, "Goal ten cells out"),
         ("swap_far2", 5, "Door, goal two out"), ("swap_near2", 5, "Door, goal two in"), ("swap", 5, "Door only")]


def app_maze(d: Data) -> None:
    body, passed = [], {}
    for i, (w, label, _) in enumerate(MAZES):
        for j, (edit, m, name) in enumerate(EDITS):
            r = d.maze[w, edit, "pair", m]
            f = lambda k: float(r[k])
            if m == 5:
                passed[label, edit] = f("acc_diff_lo") > -5 and f("rounds_diff_hi") < 0
            other = f"{f('acc_U'):.2f}"
            body.append((r"\addlinespace[3pt]" if i and j == 0 else "") + f"{label if j == 0 else ''} & {name} & {m} & {int(r['n_units']):,} & {f('acc_R'):.2f} & {f('acc_F'):.2f} & {other} & "
                        f"{gap(f('acc_diff'), f('acc_diff_lo'), f('acc_diff_hi'))} & {f('rounds_R'):.2f} / {f('rounds_F'):.2f} & {gap(f('rounds_diff'), f('rounds_diff_lo'), f('rounds_diff_hi'))} \\\\")
    inward = [passed[k] for k in passed if k[1] == "near_10"]
    rest = {g: [passed[k] for k in passed if k[1] != "near_10" and (k[0] in ("W1", "W2")) == g] for g in (True, False)}
    assert all(inward) and len(inward) == 6 and (sum(rest[True]), len(rest[True])) == (3, 8)
    LOG.append(f"maze edits other than the shortening that pass at m=5: W1/W2 {sum(rest[True])}/8, W3-W6 {sum(rest[False])}/16")
    write("app_maze.tex", [
        star("llcrrrrrrr"),
        r"& & Score & & State & Fresh & Other maze's & Accuracy gap & Updates & Update gap \\",
        r"& Edit & read from & Pairs & kept & start & state & [95\% interval] & kept / fresh & [95\% interval] \\\midrule",
    ], body)


def app_settled(d: Data) -> None:
    """Every checkpoint: which wrong answers are approved, and what the verdict at update 16 agrees with."""
    body = []
    groups = [(name, "Sudoku", cks) for name, cks, _, _ in CASES] + [("Maze-Hard", "Maze-Hard", MAZE_HARD)]
    for i, (name, task, cks) in enumerate(groups):
        body.append((r"\addlinespace[3pt]" if i else "") + rf"\multicolumn{{13}}{{@{{}}l}}{{\emph{{{'Sudoku: ' + name[0].lower() + name[1:] if task == 'Sudoku' else name}}}}}\\")
        for ck in cks:
            out = []
            for setting in ("standard", "edited"):
                r = d.settled[task, ck, setting]
                share = lambda k: two(100 * int(r[k]) / int(r["runs"]))
                out += [of(int(r["wrong_settled_approved"]), int(r["wrong_settled"])), of(int(r["wrong_changing_approved"]), int(r["wrong_changing"])), share("verdict_is_right"), share("verdict_is_valid"), share("verdict_is_settled")]
            body.append(f"{NAMES[ck]} & {int(d.settled[task, ck, 'standard']['runs']):,} & " + " & ".join(out[:5]) + f" & {int(d.settled[task, ck, 'edited']['runs']):,} & " + " & ".join(out[5:]) + r" \\")
    write("app_settled.tex", [
        star("lrrrrrrrrrrrr"),
        r"& \multicolumn{6}{c}{Standard test} & \multicolumn{6}{c}{Edited, state kept} \\",
        r"\cmidrule(lr){2-7}\cmidrule(l){8-13}",
        r"& & \multicolumn{2}{c}{Wrong: approved / seen} & \multicolumn{3}{c}{Verdict matches (\%)} & & \multicolumn{2}{c}{Wrong: approved / seen} & \multicolumn{3}{c}{Verdict matches (\%)} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(lr){9-10}\cmidrule(l){11-13}",
        r"Checkpoint & Runs & settled & changing & right & valid & settled & Runs & settled & changing & right & valid & settled \\\midrule",
    ], body)


def app_same_state(d: Data) -> None:
    body = []
    fall = lambda x: signed(-100 * float(x), 1) + r"\%"
    for i, (name, cks, _, _) in enumerate(CASES):
        body.append((r"\addlinespace[3pt]" if i else "") + rf"\multicolumn{{6}}{{@{{}}l}}{{\emph{{{name}}}}}\\")
        for ck in cks:
            r = d.state["Sudoku", ck]
            n = int(r["old_grid_at_1"])
            same = f"{float(r['auroc_same_grid']):.3f} & {of(int(r['approved_edited']), n)}" if n else "--- & 0 / 0"
            body.append(f"{NAMES[ck]} & {float(r['auroc_standard']):.4f} & {of(n, int(r['runs']))} & {same} & ${fall(r['median_fall_b1'])}$ / ${fall(r['median_fall_b2'])}$ \\\\")
    write("app_same_state.tex", [
        star("lrrrrr"),
        r"& AUROC, & Old grid returned & AUROC, same grid, & Old grid approved & Median change of the \\",
        r"Checkpoint & standard test & at update 1 & two puzzles & on the edited puzzle & score, Set 1 / Set 2 \\\midrule",
    ], body)


def app_whole(d: Data) -> None:
    body = []
    for i, ck in enumerate(TEN[1:]):
        r = d.whole[ck]
        body.append((r"\addlinespace[3pt]" if i in (3, 6) else "") + f"{NAMES[ck]} & {int(r['runs']):,} & {one(100 * int(r['old_answer_submitted']) / int(r['runs']))} & "
                    + " & ".join(one(float(r[f"kept_from_{m}"])) for m in (1, 2, 3, 16)) + f" & {one(float(r['fresh']))} \\\\")
    write("app_whole.tex", [
        star("lrrrrrrr"),
        r"& & Old answer & \multicolumn{4}{c}{Accuracy, state kept, score first read at} & Fresh \\",
        r"\cmidrule(lr){4-7}",
        r"Checkpoint & Runs & submitted (\%) & update 1 & update 2 & update 3 & update 16 & start \\\midrule",
    ], body)


DELAYS = (1, 2, 3, 5, 16)


def app_share(d: Data) -> None:
    """Runs whose first approved answer is still the old one, against the accuracy lost to a fresh start."""
    loss = lambda r, m: float(r["fresh"]) - float(r[f"kept_{m}"])
    agree = [(float(r[f"old_answer_{m}"]) <= MARGIN) == (loss(r, m) <= MARGIN) for r in d.share.values() for m in DELAYS]
    assert (sum(agree), len(agree)) == (227, 230)
    rest = [(float(r[f"old_answer_{m}"]) <= MARGIN) == (loss(r, m) <= MARGIN) for (task, ck, _), r in d.share.items() if not (task == "Sudoku" and ck in CASES[3][1]) for m in DELAYS]
    assert (sum(rest), len(rest)) == (97, 100)
    body = []
    groups = [(name, "Sudoku", cks) for name, cks, _, _ in CASES] + [("Maze-Hard, wall on the route", "Maze-Hard", MAZE_HARD)]
    for i, (name, task, cks) in enumerate(groups):
        body.append((r"\addlinespace[3pt]" if i else "") + rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{'Sudoku: ' + name[0].lower() + name[1:] if task == 'Sudoku' else name}}}}}\\")
        for ck in cks:
            rows = [d.share[task, ck, b] for b in (("b1", "b2") if task == "Sudoku" else ("",))]
            lost = lambda m: (lambda v: "$" + signed(v[0], 1) + "$" if len(v) == 1 or signed(min(v), 1) == signed(max(v), 1) else f"${signed(min(v), 1)}$ to ${signed(max(v), 1)}$")([-loss(r, m) for r in rows])
            body.append(f"{NAMES[ck]} & " + " & ".join(f"{span([float(r[f'old_answer_{m}']) for r in rows])} & {lost(m)}" for m in (1, 3, 16)) + r" \\")
    write("app_share.tex", [
        star("lrrrrrr"),
        r"& \multicolumn{2}{c}{Read from update 1} & \multicolumn{2}{c}{Read from update 3} & \multicolumn{2}{c}{Read at update 16} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
        r"Checkpoint & old answer (\%) & gap (points) & old answer (\%) & gap (points) & old answer (\%) & gap (points) \\\midrule",
    ], body)


def app_invalid(d: Data) -> None:
    ics = [f"eqr_seed{j}" for j in range(3)]
    groups = [("ICS-EqR 0, 1, 2", ics), ("The other ten of the thirteen", [c for c in CASES[3][1] if c not in ics]), ("EqR, authors' release", CASES[2][1]), ("EqR 2077, 2177, 2277", SEEDS), (r"Attractor 0, 1, 2", ATTRACTORS)]
    body = []
    for name, cks in groups:
        out = []
        for arm in ("original_scratch", "edited_kept"):
            n = lambda k: sum(int(d.invalid[c, b, arm][k]) for c, b in cells(cks))
            out += [of(n(f"{k}_approved"), n(k)) for k in ("settled", "changing")]
        body.append(f"{name} & " + " & ".join(out) + r" \\")
    write("app_invalid.tex", [
        star("lrrrr"),
        r"& \multicolumn{2}{c}{Original puzzles, from scratch} & \multicolumn{2}{c}{Edited puzzles, state kept} \\",
        r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
        r"Checkpoints & settled & still changing & settled & still changing \\\midrule",
    ], body)



def style(size: float) -> None:
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": size, "pdf.fonttype": 42, "svg.fonttype": "none",
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})


def tidy(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set(color="#7F8E98", linewidth=0.6)
    ax.tick_params(length=2.2, width=0.6, pad=2.0, color="#7F8E98")


def save(fig, name: str, title: str) -> None:
    """Refuse to save when two pieces of figure text overlap or leave the page."""
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    texts = [t for t in fig.findobj(mpl.text.Text) if t.get_visible() and t.get_text().strip() and t.get_figure() is fig]
    boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in texts]
    for i, (a, x) in enumerate(boxes):
        assert x.x0 >= -0.5 and x.y0 >= -0.5 and x.x1 <= fig.bbox.width + 0.5 and x.y1 <= fig.bbox.height + 0.5, f"{name}: text leaves the page: {a!r}"
        for b, y in boxes[:i]:
            w = min(x.x1, y.x1) - max(x.x0, y.x0)
            h = min(x.y1, y.y1) - max(x.y0, y.y0)
            assert w <= 0.5 or h <= 0.5, f"{name}: {a!r} overlaps {b!r}"
    fig.savefig(FIGURES / name, metadata={"Title": title, "Creator": "build_tables_and_figures.py", "CreationDate": None})
    plt.close(fig)
    LOG.append(f"{name}: {len(boxes)} text items, no overlap")


def figure_example(case: dict) -> None:
    style(7.2)
    q = {"R": np.array(case["R_q"]), "F": np.array(case["F_q"])}
    state = {"R": case["R_state"], "F": case["F_state"]}
    assert (case["old_digit"], case["new_digit"], case["must_change_blanks"]) == (2, 5, 31)
    assert state["R"][0] == "obsolete_old" and q["R"][0] > 0 and (q["R"][1:4] < 0).all() and all(x == "correct" for x in state["R"][4:]) and (q["R"][4:] > 0).all()
    assert state["F"][0] != "correct" and all(x == "correct" for x in state["F"][1:]) and (q["F"][1:] > 0).all()
    fig = plt.figure(figsize=(6.75, 2.42), facecolor="white")
    title = dict(ha="center", va="center", fontsize=7.4, fontweight="bold")

    # (a) the finished grid and the edited clue
    ax = fig.add_axes([0.010, 0.155, 0.262, 0.735])
    ax.set(xlim=(0, 9), ylim=(9, 0), aspect="equal")
    ax.axis("off")
    clue, grid = (np.array(case[k]).reshape(9, 9) for k in ("inputs_old", "labels_old"))
    er, ec = case["edit_row_1idx"] - 1, case["edit_col_1idx"] - 1
    for r in range(9):
        for c in range(9):
            edited, given = (r, c) == (er, ec), clue[r, c] != 0
            ax.add_patch(Rectangle((c, r), 1, 1, fc="#FCE3D2" if edited else "#EEF3F7" if given else "white", ec="#C2CDD6", lw=0.35))
            if not edited:
                ax.text(c + 0.5, r + 0.53, str(int(grid[r, c])), ha="center", va="center", fontsize=7.0, fontweight="bold" if given else "normal", color=INK if given else "#667888")
    for k in (0, 3, 6, 9):
        ax.plot([k, k], [0, 9], color=INK, lw=1.2 if k in (0, 9) else 0.85, zorder=5)
        ax.plot([0, 9], [k, k], color=INK, lw=1.2 if k in (0, 9) else 0.85, zorder=5)
    ax.add_patch(Rectangle((ec + 0.03, er + 0.03), 0.94, 0.94, fc="none", ec=KEPT, lw=1.3, zorder=6))
    ax.text(ec + 0.5, er + 0.53, "2", ha="center", va="center", fontsize=8.1, fontweight="bold", color="#A83800", zorder=7)
    fig.text(0.141, 0.950, "(a) One clue changes", **title)
    fig.text(0.141, 0.100, "Rows, columns and boxes valid", ha="center", va="center", fontsize=6.8)
    fig.text(0.141, 0.040, "Edited clue    2 → 5", ha="center", va="center", fontsize=7.2, color="#A83800", fontweight="bold")

    # (b) the branches
    ax = fig.add_axes([0.300, 0.02, 0.300, 0.87])
    ax.set(xlim=(0, 10), ylim=(0, 10))
    ax.axis("off")
    fig.text(0.450, 0.950, "(b) Same solver, two starts", **title)

    def box(y, h, head, sub, edge, face, x=0.12, w=9.76):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.32", fc=face, ec=edge, lw=0.9))
        ax.text(x + w / 2, y + h * 0.68, head, ha="center", va="center", fontsize=6.7, fontweight="bold")
        ax.text(x + w / 2, y + h * 0.29, sub, ha="center", va="center", fontsize=6.55, color="#3A4B59")

    box(7.95, 1.92, "Solve the original puzzle", "save at first approval if correct", "#64748B", "#F1F5F9")
    box(5.35, 1.92, "Control", "original puzzle, one update", "#64748B", "white", 1.45, 8.43)
    box(2.93, 1.92, "State kept", "edited puzzle, 32 updates", KEPT, "#FFF7F2", 1.45, 8.43)
    box(0.12, 1.92, "Fresh start", "edited puzzle, 32 updates", FRESH, "#F0F7FC")
    ax.plot([0.72, 0.72], [7.95, 3.89], color="#556677", lw=0.9)
    for y in (6.31, 3.89):
        ax.add_patch(FancyArrowPatch((0.72, y), (1.45, y), arrowstyle="-|>", mutation_scale=7, lw=0.9, color="#556677", shrinkA=0, shrinkB=0))

    # (c) the score after the edit
    ax = fig.add_axes([0.672, 0.165, 0.320, 0.715])
    fig.text(0.826, 0.950, "(c) First approval is wrong", **title)
    ax.axhline(0, color=GREY, lw=0.8, ls=(0, (5, 3)), zorder=1)
    t = np.arange(1, 17)
    for key, color, ls in (("F", FRESH, (0, (4, 2))), ("R", KEPT, "-")):
        ax.plot(t, q[key], color=color, lw=1.4, ls=ls, zorder=2 if key == "F" else 3)
        for x, y, s in zip(t, q[key], state[key]):
            old = s == "obsolete_old"
            ax.scatter([x], [y], s=44 if old else 19, marker="X" if old else "o", fc=color if old or s == "correct" else "white", ec="white" if old or s == "correct" else color, lw=0.5 if old or s == "correct" else 1.0, zorder=5)
    ax.text(0.62, 13.3, "Old grid approved", fontsize=6.4, fontweight="bold", color="#A83800", va="center")
    ax.add_patch(FancyArrowPatch((1, 12.4), (1, q["R"][0] + 0.9), arrowstyle="-|>", mutation_scale=7, lw=0.9, color=KEPT, shrinkA=0, shrinkB=0, zorder=6))
    ax.text(4.75, -9.9, "Revising", fontsize=6.2, va="center")
    ax.text(5.5, 6.9, "Correct from update 5", fontsize=6.75, ha="left", va="center")
    ax.text(16.3, -1.1, "Threshold", fontsize=6.65, ha="right", va="center", color="#445261")
    ax.legend(handles=[Line2D([], [], color=KEPT, lw=1.5, label="State kept"), Line2D([], [], color=FRESH, lw=1.5, ls=(0, (4, 2)), label="Fresh start")],
              loc="lower right", bbox_to_anchor=(1.02, 0.12), frameon=False, fontsize=6.9, handlelength=2.1, labelspacing=0.3)
    ax.set(xlim=(0.4, 16.6), ylim=(-12.6, 14.2), xticks=[1, 2, 5, 8, 12, 16], yticks=[-10, -5, 0, 5, 10])
    ax.tick_params(labelsize=6.4)
    ax.set_xlabel("Update after the edit", fontsize=6.8, labelpad=1.5)
    ax.set_ylabel("Stopping score", fontsize=6.8, labelpad=1.0)
    tidy(ax)
    save(fig, "protocol_case_study.pdf", "One edited clue, the matched branches, and the stopping score of EqR 2177")


def figure_delay(d: Data) -> None:
    """Common y scale. The unpadded blue envelope spans actual checkpoint/set minima and maxima."""
    style(7.6)
    fig, axes = plt.subplots(1, 4, figsize=(6.75, 2.12), sharey=True, facecolor="white")
    fig.subplots_adjust(left=.068, right=.991, bottom=.205, top=.807, wspace=.114)
    titles = ["Attractor", "EqR 2077, 2177, 2277", "Original EqR", "Remaining 13"]
    subs = ["3 checkpoints", "3 checkpoints", "Default noise", "HRM, TRM, GRAM, ICS-EqR"]
    m=np.arange(1,17)
    dash={"b1":"-", "b2":(0,(3.5,2))}
    for ax, (_, cks, _, _), title, sub in zip(axes, CASES, titles, subs):
        fresh = [d.first[c,b,"fresh",1][0] for c,b in cells(cks)]
        for y in (25,50,75,100):
            ax.axhline(y,color="#DEE5EA",lw=.55,zorder=0)
        lo,hi=min(fresh),max(fresh)
        ax.axhspan(lo,hi,fc=FRESH,alpha=.22,lw=0,zorder=1)
        for y in (lo,hi):
            ax.axhline(y,color=FRESH,lw=.65,zorder=2)
        for c,b in cells(cks):
            v=[d.first[c,b,"retained",k][0] for k in m]
            ax.plot(m,v,color=KEPT if b=="b1" else "#793807",lw=1.25 if b=="b1" else .90,
                    ls=dash[b],zorder=3 if b=="b1" else 4)
            ax.scatter([1,3],[v[0],v[2]],s=8,fc=KEPT if b=="b1" else "#793807",ec="none",zorder=5)
        ax.set(xlim=(.55,16.4),ylim=(-3.5,104),xticks=[1,3,8,16],yticks=[0,25,50,75,100])
        ax.tick_params(labelsize=7.0)
        ax.set_title(title,fontsize=7.25,fontweight="bold",pad=11.2)
        ax.text(.5,1.032,sub,transform=ax.transAxes,ha="center",va="bottom",fontsize=6.5,color="#344755")
        tidy(ax)
    axes[0].set_ylabel("Submission accuracy (%)",fontsize=7.25,labelpad=1.0)
    axes[0].legend(handles=[Line2D([],[],color=FRESH,lw=2,label="Fresh starts"),
                Line2D([],[],color=KEPT,lw=1.4,label="Kept, Set 1"),
                Line2D([],[],color="#793807",lw=1.15,ls=dash["b2"],label="Kept, Set 2")],
                loc="center",bbox_to_anchor=(.52,.43),frameon=False,fontsize=7.1,handlelength=1.8,labelspacing=.5)
    fig.text(.528,.038,"Earliest update at which the solver may stop",ha="center",va="center",fontsize=7.6)
    axes[3].text(11.7,21,"8 stay at 0%",fontsize=6.8,ha="center",va="center",color="#394856")
    save(fig,"delay_curves.pdf","Submission accuracy by first allowed score check")


def figure_reversals(d: Data) -> None:
    """Matched transitions. Plot both rates on one scale and show withdrawals conditional on initial approval."""
    style(7.35)
    rows=read("paired_approvals.csv")
    assert len(rows)==len({(r["checkpoint"],r["batch"]) for r in rows})==40
    for r in rows:
        a,b,c,h=[int(r["old_both_approve_t1_t2_"+code]) for code in ("11","10","01","00")]
        chk=d.same[r["checkpoint"],r["batch"]]
        assert [a+b+c+h,a+b,a+c]==[int(chk[q]) for q in ("old_at_1_and_2","of_these_approved_at_1","of_these_approved_at_2")]
        assert (int(r["warm_wrong_approved16"]),int(r["fresh_wrong_approved16"])) == tuple(
            sum(int(d.v[r["checkpoint"],r["batch"],arm][k]) for k in ("invalid_approved","valid_wrong_approved")) for arm in ("warm","fresh"))
    labels=["EqR 2177","EqR 2277","EqR 2077","Original EqR","Attractor (3)","Remaining 13"]
    groups=[[SEEDS[i]] for i in (1,2,0)]+[CASES[2][1],ATTRACTORS,CASES[3][1]]
    fig=plt.figure(figsize=(3.25,2.12),facecolor="white")
    ax=fig.add_axes([.307,.215,.388,.630])
    ax.set(xlim=(-4,104),ylim=(5.48,-.52),xticks=[0,50,100],yticks=[])
    ax.set_xticklabels(["0","50","100"])
    for x in [0,50,100]:
        ax.axvline(x,lw=.6,c="#DEE5EA",zorder=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(axis="x",length=0,labelsize=7,pad=1)
    for j,(lab,cks) in enumerate(zip(labels,groups)):
        a,b,c,h=[sum(int(r["old_both_approve_t1_t2_"+code]) for r in rows if r["checkpoint"] in cks) for code in ("11","10","01","00")]
        x1,x2=100*(a+b)/(a+b+c+h),100*(a+c)/(a+b+c+h)
        ax.plot([x1,x2],[j,j],color="#899AA6",lw=1.5)
        ax.scatter(x1,j,marker="o",s=36,facecolor="white",linewidths=1.3,edgecolor=KEPT,zorder=4)
        ax.scatter(x2,j,marker="D",s=12,facecolor=FRESH,linewidths=0,zorder=5)
        y=.215+.630*(5.48-j)/6
        fig.text(.285,y,lab,fontsize=7.1,ha="right",va="center")
        fig.text(.985,y,f"{b:,} / {a+b:,}",fontsize=7.05,ha="right",va="center")
    fig.text(.02,.928,"Checkpoint",fontsize=7.15,weight="bold",va="center")
    fig.text(.985,.928,"Withdrawn",fontsize=7.1,weight="bold",ha="right",va="center")
    for x,lab,color,mark in [(.326,"Step 1",KEPT,"o"),(.548,"Step 2",FRESH,"D")]:
        fig.add_artist(Line2D([x],[.928],ls="",marker=mark,ms=5.4 if mark=="o" else 3.5,mfc="white" if mark=="o" else color,mec=color,mew=1.1,transform=fig.transFigure))
        fig.text(x+.026,.928,lab,fontsize=7.0,va="center",color=INK)
    fig.text(.50,.045,"Old grid approved (%)",ha="center",va="center",fontsize=7.2)
    save(fig,"old_grid_approvals.pdf","Approval of the same obsolete grid at updates 1 and 2")


def figure_hold() -> None:
    style(6.9)
    rows = [r for r in read("state_dependence.csv") if r["checkpoint"].startswith("ICS-EqR")]
    pick = lambda e, ck: [r for r in rows if r["experiment"] == e and r["checkpoint"] == ck]
    names = [f"ICS-EqR {j}" for j in range(3)]
    looks = {names[0]: ("s", "white"), names[1]: ("^", KEPT), names[2]: ("o", KEPT)}
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.25, 1.86), sharey=True, facecolor="white", gridspec_kw=dict(width_ratios=[1, 1.22]))
    fig.subplots_adjust(left=0.118, right=0.992, bottom=0.262, top=0.880, wspace=0.10)
    fresh = [float(r["fresh_all_three"]) for ck in names for r in pick("distance", ck)]
    for ax, band in ((a, fresh), (b, [float(r["fresh"]) for ck in names for r in pick("parts", ck)])):
        for y in (25, 50, 75, 100):
            ax.axhline(y, color="#E3E8EC", lw=0.5, zorder=0)
        ax.axhspan(min(band), max(band), color=FRESH, alpha=0.40, lw=0, zorder=1)
    for ck in names:
        marker, face = looks[ck]
        for ax, e, cols in ((a, "distance", ("d1", "d4", "d16")), (b, "parts", ("near_near", "near_far", "far_near", "far_far"))):
            v = np.array([[float(r[c]) for c in cols] for r in pick(e, ck)])
            assert v.shape == (2, len(cols)) and np.abs(v[0] - v[1]).max() < 7
            x = np.arange(v.shape[1])
            if e == "distance":
                ax.plot(x, v.mean(0), color=KEPT, lw=1.1, zorder=3)
            else:
                for k in [0,2]: ax.plot(x[k:k+2],v.mean(0)[k:k+2],color=KEPT,lw=1.1,zorder=3)
            ax.scatter(np.tile(x, 2), v.ravel(), marker=marker, s=13, fc=face, ec=KEPT, lw=0.8, zorder=4)
    a.set(xlim=(-0.3, 2.3), ylim=(-4, 104), xticks=[0, 1, 2], yticks=[0, 25, 50, 75, 100])
    a.set_xticklabels(["1", "4", "16"])
    b.set(xlim=(-0.4, 3.4), xticks=[0, 1, 2, 3])
    b.set_xticklabels(["near", "far", "near", "far"])
    for ax in (a, b):
        ax.tick_params(labelsize=6.3)
        tidy(ax)
    b.axvline(1.5, color="#B8C3CB", lw=0.6, ls=(0, (2, 2)), zorder=1)
    a.set_ylabel("Accuracy at update 16 (%)", fontsize=6.3, labelpad=1.0)
    a.set_title("(a) Source puzzle", fontsize=6.9, fontweight="bold", pad=4.5)
    b.set_title("(b) State components", fontsize=6.9, fontweight="bold", pad=4.5)
    a.set_xlabel("Clues that differ", fontsize=6.3, labelpad=1.5)
    a.text(-0.2, max(fresh) + 2.0, "fresh start", fontsize=6.0, ha="left", va="bottom", color="#00507D")
    at = lambda x: b.get_position().x0 + b.get_position().width * (x + 0.4) / 3.8
    fig.text(at(1.5), 0.155, "reasoning", ha="center", va="center", fontsize=6.55, color="#3A4B59")
    fig.text(at(0.5), 0.062, "answer: near", ha="center", va="center", fontsize=6.3, fontweight="bold")
    fig.text(at(2.5), 0.062, "answer: far", ha="center", va="center", fontsize=6.3, fontweight="bold")
    b.legend(handles=[Line2D([], [], color=KEPT, lw=0, marker=looks[n][0], ms=3.6, mfc=looks[n][1], mec=KEPT, mew=0.8, label=n) for n in names],
             loc="center left", bbox_to_anchor=(-0.02, 0.665), frameon=False, fontsize=5.8, handletextpad=0.1, labelspacing=0.25, borderpad=0)
    save(fig, "old_answer_hold.pdf", "Source puzzle and state component comparisons")


def figure_outcomes(d: Data) -> None:
    style(7.6)
    keys = ["submitted_correct", "wrong_right16", "wrong_wrong16_ever32", "never32"]
    looks = [(FRESH, None, "Right when submitted"), ("#E69F00", None, "Wrong when submitted, right at update 16"),
             ("#5B2C82", "////", "Wrong at both, right at some other update"), ("#DCE3E8", None, "Never right within 32 updates")]
    fig = plt.figure(figsize=(6.75, 5.25), facecolor="white")
    rows, y = [], 0.0
    for name, cks, _, _ in CASES:
        rows.append((None, name, y + 0.12))
        y += 1.05
        for ck in cks:
            rows.append((ck, NAMES[ck], y))
            y += 1.0
        y += 0.35
    y -= 0.35
    bottom, top = 0.058, 0.872
    at = lambda v: top - (top - bottom) * (v + 0.5) / y
    for i, (color, hatch, label) in enumerate(looks):
        x, h = (0.015, 0.505)[i % 2], (0.978, 0.948)[i // 2]
        fig.add_artist(Rectangle((x, h - 0.009), 0.020, 0.018, fc=color, ec="white" if hatch else "none", hatch=hatch or "", lw=0.3, transform=fig.transFigure))
        fig.text(x + 0.027, h, label, va="center", fontsize=7.2)
    fig.add_artist(Line2D([0.024, 0.024], [0.907, 0.929], color=INK, lw=1.8, transform=fig.transFigure))
    fig.text(0.042, 0.918, "Fresh start, first positive score", va="center", fontsize=7.2)
    for name, label, v in rows:
        if name is None:
            fig.text(0.015, at(v), label, va="center", fontsize=7.6, fontweight="bold")
        else:
            fig.text(0.245, at(v), label, va="center", ha="right", fontsize=7.4)
    for j, (b, s) in enumerate(SETS):
        ax = fig.add_axes([0.260 + 0.372 * j, bottom, 0.340, top - bottom])
        ax.set(ylim=(y - 0.5, -0.5), xlim=(0, 100), yticks=[], xticks=[0, 25, 50, 75, 100])
        ax.set_xticklabels(["0", "25", "50", "75", "100"])
        ax.tick_params(labelsize=7.0)
        for ck, _, v in rows:
            if ck is None:
                continue
            r = d.runs[ck, b]
            assert int(r["warm_correct_wrong16"]) == 0
            parts = [float(r[f"warm_{k}_pct"]) for k in keys]
            assert math.isclose(sum(parts), 100, abs_tol=1e-6)
            left = 0.0
            for width, (color, hatch, _) in zip(parts, looks):
                if width > 0:
                    ax.barh(v, width, left=left, height=0.72, color=color, hatch=hatch, edgecolor="white" if hatch else "none", linewidth=0.25 if hatch else 0, zorder=2)
                left += width
            f = float(r["fresh_submitted_correct_pct"])
            ax.plot([f, f], [v - 0.43, v + 0.43], color=INK, lw=1.6, solid_capstyle="butt", zorder=5)
        for x in (25, 50, 75):
            ax.axvline(x, color="white", lw=0.5, zorder=3)
        tidy(ax)
        ax.spines["left"].set_visible(False)
        fig.text(0.430 + 0.372 * j, 0.886, f"Set {s} (puzzle-weighted %)", ha="center", va="center", fontsize=7.8, fontweight="bold")
    save(fig, "trajectory_outcomes.pdf", "What happened after the first positive score, state kept")


def main() -> None:
    for path in (TABLES, FIGURES):
        path.mkdir(parents=True, exist_ok=True)
    d = Data()
    for (ck, b), r in d.runs.items():
        for start, k in (("retained", "warm"), ("fresh", "fresh")):
            assert math.isclose(d.first[ck, b, start, 1][0], float(r[f"{k}_submitted_correct_pct"]), abs_tol=1e-6)
            assert math.isclose(d.first[ck, b, start, 16][0], float(r[f"{k}_fixed16_pct"]), abs_tol=1e-6)
    check_cases(d)
    for build in (table_settled, table_cases, table_perfect, table_maze_hard, table_remedies, table_errors, table_timing, table_maze, app_delay, app_delay_gaps, app_first_wrong, app_rules, app_restart, app_gaps,
                  app_same_run, app_errors_by_panel, app_gar, app_device, app_assets, app_pairs, app_maze, app_settled, app_same_state, app_whole, app_share, app_invalid):
        build(d)
    figure_example(json.loads((DATA / "case_eqr2177.json").read_text(encoding="utf-8")))
    figure_reversals(d)
    figure_delay(d)
    figure_hold()
    figure_outcomes(d)
    if WORK.is_dir():
        (WORK / "build_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    print("\n".join(LOG))


if __name__ == "__main__":
    main()
