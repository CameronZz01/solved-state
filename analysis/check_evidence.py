"""Check the main results against saved counts and paired estimates."""
from collections import Counter
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
WORK = Path(__file__).resolve().parent
PAPER = WORK.parent
sys.path.insert(0, str(PAPER / "analysis"))
from build_tables_and_figures import CASES, MAZES, MAZE_HARD, Data, cells, read
CELLS = ("wrong_changing", "wrong_settled", "right_changing", "right_settled")


def decode(r):
    # If Y != S there is exactly one match. Matches with Y minus matches
    # with S must be (wrong_settled - 2*approved) + (2*x - right_changing).
    d = {k: int(v) for k, v in r.items() if v.isdigit()}
    ws, a = d["wrong_settled"], d["wrong_settled_approved"]
    rc = d["right"] - d["right_settled"]
    double_x = d["verdict_is_right"] - d["verdict_is_settled"] - ws + 2*a + rc
    assert double_x % 2 == 0
    x = double_x // 2
    rs_a = d["verdict_is_right"] - d["wrong"] + a + d["wrong_changing_approved"] - x
    d.update(right_changing=rc, right_changing_approved=x, right_settled_approved=rs_a)
    assert all(0 <= d[k+"_approved"] <= d[k] for k in CELLS)
    assert sum(d[k] for k in CELLS) == d["runs"]
    assert d["right_is_settled"] == d["runs"] - ws - rc
    out = {k: d[k] for k in ("runs", "verdict_is_right", "verdict_is_settled")}
    out.update({k+suffix: d[k+suffix] for k in CELLS for suffix in ("", "_approved")})
    out.update(disagreement=ws+rc, follows_right=ws-a+x, follows_settled=a+rc-x)
    assert out["follows_right"] - out["follows_settled"] == d["verdict_is_right"] - d["verdict_is_settled"]
    return out




d = Data()
A, E, C, D = (group for _, group, *_ in CASES)
ALL = A + E + C + D
T = ["eqr2177"]
PAIRS = {(r["checkpoint"], r["batch"]): r for r in read("paired_approvals.csv")}
assert len(ALL) == len(set(ALL)) == 20 and set(PAIRS) == set(cells(ALL))
assert len(read("paired_approvals.csv")) == 40
assert sum("_seed" in c for c in ALL) == 12



def counts(rows, *keys):
    rows = list(rows)
    return tuple(sum(int(r[k]) for r in rows) for k in keys)


def pair(group, *keys):
    return counts((PAIRS[c, b] for c, b in cells(group)), *keys)


def cross(group, prefix):
    return pair(group, *(prefix + "_" + suffix for suffix in ("11", "10", "01", "00")))


def verdict(arm, key, group=ALL):
    return sum(int(d.v[c, b, arm][key]) for c, b in cells(group))


def limits(values, places=1):
    values = list(values)
    return round(min(values), places), round(max(values), places)


def estimates(group, m=1, start="retained", index=0):
    return [d.first[c, b, start, m][index] for c, b in cells(group)]


# Abstract and Sections 1–2. Keep endpoint judgments separate from submissions.
perfect = [c for c in ALL if verdict("old_all", "errors", [c]) == 0]
assert len(perfect) == 8 and verdict("old_all", "runs", perfect) == 33600
assert [len(set(perfect) & set(g)) for g in (A,E,C,D)] == [3,2,0,3]
two = sorted(set(perfect) & set(E))
assert limits(estimates(two), 1) == (35.3, 73.5) and min(estimates(two, 3)) > 93
assert min(estimates(A)) > 91 and max(estimates(D)) == 0
j = json.loads((PAPER / "analysis/data/case_eqr2177.json").read_text())
assert (j["checkpoint"], j["batch"], j["old_digit"], j["new_digit"]) == ("eqr2177","b1",2,5)
assert sum(x == 0 and y != z for x,y,z in zip(j["inputs_old"],j["labels_old"],j["labels_new"])) == 31
assert j["R_state"][:2] == ["obsolete_old","invalid"] and j["R_q"][0] > 0 > j["R_q"][1]
assert (j["R_state"].index("correct"), j["F_state"].index("correct")) == (4,1)
assert pair(ALL,"original_runs","original_no_positive","original_wrong_first_positive","eligible") == (79200,13083,1370,64747)
assert pair(ALL,"eligible_at_1_or_2","eligible_unchanged_one_at_save","eligible_settled_at_save") == (38559,3392,5)
for (c,b), p in PAIRS.items():
    eligible = int(p["eligible"])
    old = d.approval[c,b,"original_fresh"]
    assert int(p["original_runs"]) == int(old["runs"]) == int(d.v[c,b,"old_all"]["runs"])
    assert eligible == int(old["approved"]) - int(old["wrong"]) == d.units[c,b][1]
    assert sum(int(p[f"eligible_h{k}"]) for k in range(1,17)) == eligible
    assert sum(int(p["fp16_"+s]) for s in ("11","10","01","00")) == eligible
    assert sum(int(p["both_wrong_approve16_"+s]) for s in ("11","10","01","00")) == int(p["both_wrong"])
    for arm, label, bit in (("warm","edited_retained","10"), ("fresh","edited_fresh","01")):
        v, tr, first = d.v[c,b,arm], d.runs[c,b], d.approval[c,b,label]
        assert eligible == int(v["runs"]) == int(tr["runs"]) == int(first["runs"])
        assert int(p[arm+"_correct16"]) == eligible-int(v["wrong"]) == int(tr[arm+"_fixed16"])
        fp = int(p[arm+"_wrong_approved16"])
        assert fp == int(v["errors"])-int(v["correct_rejected"]) == int(p["fp16_11"])+int(p["fp16_"+bit])
        assert int(p[arm+"_wrong_submit"]) == int(tr[arm+"_wrong"]) == int(first["wrong"])+int(p[arm+"_wrong_fallback"])
        assert int(p[arm+"_wrong_submit_later_right"]) == int(tr[arm+"_wrong_right16"])
    for m in range(1,17):
        a,u = d.first[c,b,"retained",m]
        f,v = d.first[c,b,"fresh",1]
        g = d.gaps[c,b,m,"fresh_from_1"]
        assert abs(a-f-g[0]) < 2e-7 and abs(u-v-g[3]) < 2e-7
print("Abstract, 1–2   8 perfect / 33,600 runs. Eligible 64,747 / 79,200. Checked all 40 paired cells.")

# Section 3. The clue-blind rule errs exactly on valid but wrong boards.
standard, kept = ([d.settled["Sudoku",c,arm] for c in ALL] for arm in ("standard","edited"))
fields = ("runs","wrong","wrong_changing","wrong_changing_approved","wrong_settled","wrong_settled_approved")
assert counts(standard,*fields) == (79200,13512,13484,44,28,24)
correct, persistence, total = counts(standard,"verdict_is_right","right_is_settled","runs")
assert (correct,persistence) == (79117,78383)
assert (round(100*correct/total,1),round(100*persistence/total,1)) == (99.9,99.0)
assert sum(int(r["wrong_settled"]) == 0 for r in standard) == 10
assert all(verdict("old_all","valid_wrong",[c]) <= verdict("old_all","errors",[c]) for c in ALL)
assert verdict("old_all","valid_wrong") == 24 and verdict("old_all","errors") == 83
assert verdict("old_all","correct_rejected") == 15
assert verdict("old_all","invalid_approved") + verdict("old_all","valid_wrong_approved") == 68
original = [r for r in read("first_positive_standard.csv") if r["checkpoint"] in ALL]
assert len(original) == 20 and counts(original,"approved","wrong","invalid") == (66117,1370,1338)
maze = [d.settled["Maze-Hard",c,"standard"] for c in MAZE_HARD]
assert counts(maze,"valid_but_longer",*fields[1:]) == (794,972,44,2,928,876)
for task, digits, expected in [("Sudoku",3,(.997,1)), ("Maze-Hard",2,(.50,.64))]:
    assert limits((float(d.state[task,c]["auroc_standard"]) for c in MAZE_HARD), digits) == expected
print("3              79,117 correct verdicts. Rule-only 24 errors vs 83. Maze-Hard 876/928 and 2/44.")

# Section 4. Joint checks use integer margins rather than rounded percentages.
assert counts(kept,*fields) == (64747,36575,1519,85,35056,34969)
assert pair(ALL,"fresh_wrong_approved16","warm_wrong_approved16","both_wrong") == (56,35054,2567)
assert cross(ALL,"fp16") == (56,34998,0,29693)
assert cross(ALL,"both_wrong_approve16") == (56,1753,0,758)
assert cross(ALL,"same_wrong_approve16") == (26,0,0,2)
assert (verdict("fresh","wrong"), verdict("warm","wrong")) == (3384,36575)
assert (verdict("fresh","valid_wrong"), verdict("warm","valid_wrong")) == (52,34660)
assert (verdict("warm","errors",D),verdict("warm","errors")) == (34763,35063)
assert counts([r for r in read("copied_clue_at_16.csv") if r["checkpoint"] in ALL],
              "invalid_approved","copied_clue_approved") == (466,421)
assert counts((d.invalid[c,b,"edited_kept"] for c,b in cells([c for c in MAZE_HARD if c.startswith("eqr")])),
              "settled_approved","settled") == (393,403)
assert sum(r["wrong_settled_approved"] == r["runs"] for r in kept) == 7
for rows, expected in [(standard,(24,28,778,789)),(kept,(34969,35056,245,252))]:
    assert counts(map(decode,rows),"wrong_settled_approved","wrong_settled","right_changing_approved","right_changing") == expected
for c, expected in [("eqr2177",(0,58,22,22,80)), ("eqr2077",(29,29,11,11,11))]:
    r = decode(d.settled["Sudoku",c,"edited"])
    assert counts([r],"wrong_settled_approved","wrong_settled","right_changing_approved","right_changing","follows_right") == expected
    assert counts([d.settled["Sudoku",c,"standard"]],"wrong_settled","runs") == (0,4800)
r = decode(d.settled["Sudoku","eqr2177","edited"])
assert round(100*r["verdict_is_settled"]/r["runs"],1) == 98.0
states = [d.state["Sudoku",c] for c in D]
assert counts(states,"runs","old_grid_at_1","approved_edited") == (37219,37218,37216)
assert limits((float(x["auroc_same_grid"]) for x in states),2) == (.49,.62)
assert limits((float(x["auroc_standard"]) for x in states),3) == (.995,1)
r = d.state["Sudoku","eqr2177"]
assert round(float(r["auroc_same_grid"]),3) == .971 and counts([r],"approved_edited","old_grid_at_1") == (1421,1514)
assert counts([r for r in read("input_reached.csv") if r["checkpoint"] in D],"runs","outputs_differ") == (31213,31213)
whole = list(d.whole.values())
rates = [100*int(r["old_answer_submitted"])/int(r["runs"]) for r in whole]
assert len(rates) == 9 and sum(x >= 99.8 for x in rates) == 8 and round(min(rates)) == 71
assert all(round(100*(1-float(r["clue_agreement"]))) == 89 for r in whole)
assert sum(float(r["kept_from_3"]) > 50 for r in whole) == 2
print("4              Fresh 56/3,384 wrong vs kept 35,054/36,575. Both wrong 56 / 1,753 / 0 / 758.")

# Section 5. Delay selection uses puzzle-weighted estimates, not ratios of counts.
assert pair(T,"eligible","warm_wrong_approved16","warm_wrong_submit","warm_wrong_first_positive",
            "warm_wrong_fallback","warm_wrong_submit_later_right") == (4035,1,2492,2410,82,2273)
assert verdict("warm","errors",T) == 1
for group, expected in [(T,(11,295,0,48)), (E,(185,447,0,52))]:
    a,b,c,e = cross(group,"old_both_approve_t1_t2")
    assert (a,b,c,e) == expected
    assert (a+b+c+e, a+b, b) == ((354,306,295) if group == T else (684,632,447))
    assert counts((d.same[k] for k in cells(group)), "old_at_1_and_2","of_these_approved_at_1",
                  "of_these_approved_at_2") == (a+b+c+e,a+b,a+c)
premature, t1 = pair(E,"warm_wrong_first_positive","warm_wrong_at_1_positive")
assert (premature,t1) == (4532,4453) and round(100*t1/premature) == 98
assert [limits(estimates(E,m)) for m in (1,3)] == [(35.3,73.5),(93.4,96.4)]
for b in ("b1","b2"):
    first_ok = min(m for m in range(1,17) if all(d.gaps[c,b,m,"fresh_from_1"][0] >= -2 for c in E))
    assert first_ok == 3
delayed = [d.gaps[c,b,3,"fresh_from_1"] for c,b in cells(E)]
assert limits((g[0] for g in delayed),2) == (0,2.48)
assert limits((g[3] for g in delayed),2) == (.69,1.36)
assert sum(lo <= 0 <= hi for _,lo,hi,*_ in (d.gaps[c,b,3,"fresh_from_m"] for c,b in cells(E))) == 5
assert [limits(estimates(C,m)) for m in (1,3,16)] == [(7.1,7.8),(68.5,70.1),(86.1,87.5)]
assert limits(-d.gaps[c,b,16,"fresh_from_1"][0] for c,b in cells(C)) == (2.3,4.4)
assert limits(estimates(["released_eqr_noise0.01"])) == (56.9,57.4)
assert counts((d.approval[c,b,"edited_retained"] for c,b in cells(D)), "runs","old_grid","old_plus_clue") == (37219,37218,1)
assert limits(estimates(D,1,"fresh")) == (86.9,96.7)
old32 = [r for r in read("old_grid_at_every_update.csv") if r["checkpoint"] in D and r["runs"] == r["old_at_all_32"]]
assert len(old32) == 16 and len({r["checkpoint"] for r in old32}) == 8
assert counts(old32,"runs","updates_with_old") == (20980,20980*32)
reach = [d.reach[c,b,"warm"] for c,b in cells(D)]
assert round(max(reach),1) == 50.2 and round(min(f-r for f,r in zip(estimates(D,1,"fresh"),reach)),1) == 43.8
parts = [r for r in read("state_dependence.csv") if r["experiment"] == "parts"]
eq = [r for r in read("state_dependence.csv") if r["experiment"] == "distance" and "EqR" in r["checkpoint"]]
assert [limits((float(r[k]) for r in eq),0) for k in ("near","far")] == [(1,42),(36,82)]
answer = [abs(float(r[f"far_{u}"])-float(r[f"near_{u}"])) for r in parts if "EqR" in r["checkpoint"] for u in ("near","far")]
reason = [abs(float(r[f"{u}_far"])-float(r[f"{u}_near"])) for r in parts for u in ("near","far")]
assert limits(answer,0) == (34,82) and max(reason) <= 2.7 and len({r["checkpoint"] for r in parts}) == 7
assert limits(estimates(A)) == (91.9,95.2)
assert limits(-d.gaps[c,b,1,"fresh_from_1"][3] for c,b in cells(A)) == (.2,.8)
attract = [d.state["Sudoku",c] for c in A]
assert counts((d.same[k] for k in cells(A)),"old_at_1_approved","old_at_1") == (83,94)
assert sum(int(r["old_grid_at_1"]) > 0 for r in attract) == 2
assert max(100*int(r["old_grid_at_1"])/int(r["runs"]) for r in attract) <= 1.4  # pooled per checkpoint
assert [round(float(d.hard[c,"on",1]["kept"])) for c in MAZE_HARD[:3]] == [26,96,95]
assert sum(float(d.hard[c,"on",5]["gap"]) >= -2 for c in MAZE_HARD) == 4
off = [d.hard[c,"off",1] for c in MAZE_HARD if float(d.hard[c,"off",1]["low95"]) > 0]
assert len(off) == 5 and limits((100*(1-float(r["kept_updates"])/float(r["fresh_updates"])) for r in off),0) == (16,28)
print("5              EqR 2177 withdrawals 295/306, three seeds 447/632. Earliest shared check m=3.")

# Section 6. Compare policy outcomes at the specified update budgets.
assert limits(estimates(ALL,1,"fresh")) == (86.9,96.7)
assert limits(estimates(ALL,1,"fresh",1)) == (2.7,5.9)
for group, race in [(D,(0,35)),(E,(46.8,76.6))]:
    assert limits(d.rules[c,b,"both","race"][0] for c,b in cells(group)) == race
    retry = [float(d.retry[c,b,"warm_fresh"]["final_correct_pct"]) for c,b in cells(group)]
    rank = [float(d.choose[c,b,"warm_fresh"]["correct_pct"]) for c,b in cells(group)]
    if group == D:
        assert limits(retry) == (0,47.4) and limits(rank) == (42.8,82.4)
    else:
        assert limits(retry+rank) == (97.3,98.7)
gar = read("external_gar_nonnegative.csv")
for arm, expected in [("old_all",(349,349)),("warm",(2035,0))]:
    assert counts((r for r in gar if r["arm"]==arm),"wrong","wrong_rejected") == expected
matched = [d.compare[c,b,"warm_fresh_rank","fresh_board32"] for c,b in cells(D)]
assert len(matched) == 26 and all(float(r["high95_pp"]) < 0 for r in matched)
assert limits(-float(r["delta_pp"]) for r in matched) == (14.7,51.5)
tree = {(name,m): d.maze[w,"near_10",unit,m] for w,name,unit in MAZES for m in (1,5)}
def passes(row):
    return float(row["acc_diff_lo"]) > -5 and float(row["rounds_diff_hi"]) < 0

assert len(MAZES) == 6 and all(passes(tree[name,5]) for _,name,_ in MAZES)
for name, diff, saved in [("W1",4.4,41),("W2",-1.1,48)]:
    r = tree[name,5]
    assert round(float(r["acc_diff"]),1) == diff
    assert round(100*(1-float(r["rounds_R"])/float(r["rounds_F"]))) == saved
assert tuple(round(float(tree["W2",5][k]),1) for k in ("acc_diff_lo","acc_diff_hi")) == (-3.1,.8)
assert limits((-float(tree[name,1]["acc_diff"]) for _,name,_ in MAZES),0) == (24,61)
other = [d.maze[w,e,"pair",5] for w,_,_ in MAZES for e in ("far_10","swap_far2","swap_near2","swap")]
assert len(other) == 24 and sum(map(passes,other)) == 8
print("6              26/26 equal-cost intervals favor fresh. Tree-maze criteria 6/6 and 8/24.")

# Section 8. Cross-check the screen against the earlier snapshot and the continuous gaps.
screen = read("screen_details.csv")
assert len(screen) == len({(r["task"],r["checkpoint"],r["batch"],r["m"]) for r in screen}) == 230
confusion = Counter()
for r in screen:
    ref = d.share[r["task"],r["checkpoint"],r["batch"]]
    gap = float(r["kept_pct"]) - float(r["fresh_from_1_pct"])
    rate = float(r["old_answer_pct"])
    assert abs(gap-float(r["gap_pp"])) < 1e-7
    assert abs(rate-float(ref["old_answer_"+r["m"]])) < 1e-7
    assert abs(gap-float(ref["kept_"+r["m"]])+float(ref["fresh"])) < 1e-7
    confusion[rate > 2, gap < -2] += 1
assert confusion == {(True,True):160,(False,True):2,(True,False):1,(False,False):67}
assert any(r["task"] == "Maze-Hard" and float(r["old_answer_pct"]) == 0 and float(r["gap_pp"]) < -2 for r in screen)
print("8              Screening sensitivity 160/162. False alarms 1/68. Total 230 settings.")

# Paired, run-weighted diagnostics used in the discussion and Appendix B.
assert pair(ALL, "fresh_wrong_settled","fresh_wrong_settled_approved","fresh_wrong_changing","fresh_wrong_changing_approved","fresh_right_changing","fresh_right_changing_approved") == (54,50,3330,6,322,314)
assert cross(ALL,"same_wrong_approve16")== (26,0,0,2)
assert sum(pair([c],"warm_wrong_approved16") > pair([c],"fresh_wrong_approved16") for c in ALL)==19
assert pair(["attractor_seed0"],"warm_wrong_approved16","fresh_wrong_approved16")== (0,0)
assert round(100*54/3384,1)==1.6 and round(100*35056/36575,1)==95.8
assert round(float(d.state["Sudoku","eqr2177"]["lower_on_edited"])*1514)==1513
assert (sum(int(v["agree"]) for v in screen),len(screen))==(227,230)
assert verdict("warm","errors",D)==34763
print("Pairs          19 increases, one tie at zero. 28 identical wrong grids, no decision switches.")
