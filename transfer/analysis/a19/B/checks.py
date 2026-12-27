"""Synthetic verification for B. No external data or tokenizer needed."""
import math
import unittest
import random

from fit import (SEEDS, M, m, CELLS, LOW, HIGH, test_sk, sign, ci, linear, collect,
                 spread, Square, pool, pair_stats)
from raw import (CAP, common, training, clip_share, seconds, group_values, count_tokens)


def design():
    # The two frozen squares in wave-major order, slot 0 first.
    layouts = ("R2 R3 S3 S2", "R3 S3 S2 R2", "S3 S2 R2 R3", "S2 R2 R3 S3",
               "S3 S2 R3 R2", "S2 R2 S3 R3", "R3 S3 R2 S2", "R2 R3 S2 S3")
    rows = []
    for w, line in enumerate(layouts, start=1):
        for g, cell in enumerate(line.split()):
            s = int(cell[1])
            q = 1 if w <= 4 else 2
            y = (s - 1) * 3 * (cell[0] == "R") + w + 10 * g
            rows.append(dict(id=f"r{w}_{g}", seed=s, arm=cell[0], wave=w, slot=g,
                             square=q, a2=(w, g) == (6, 3), y=y, valid=True))
    return rows


class PrimitiveTests(unittest.TestCase):
    def test_classification(self):
        self.assertEqual(test_sk([LOW, HIGH], [LOW - 1., HIGH + 1.], True), "equal")
        self.assertEqual(test_sk([LOW, HIGH], [LOW - 1., HIGH + 1.], False), "unresolved")
        self.assertEqual(test_sk([LOW, HIGH], [LOW - 1., HIGH + 1.], None), "unresolved")
        self.assertEqual(test_sk([LOW, -.01], [LOW - .01, -.001], None), "small")
        self.assertEqual(test_sk([.01, HIGH], [.001, HIGH + .01], None), "small")
        self.assertEqual(test_sk([HIGH, HIGH + .02], [HIGH, HIGH + .03], True), "unresolved")
        self.assertEqual(test_sk([LOW - .02, LOW], [LOW - .03, LOW], True), "unresolved")
        self.assertEqual(test_sk([.2, .2], [.19, .21], False), "material")
        self.assertEqual(test_sk([-.2, -.2], [-.21, -.19], False), "material")
        self.assertEqual(test_sk([.01, .03], [0., .05], True), "equal")
        self.assertIsNone(test_sk(None, None, True))
        for h in (0., math.log(1.344), math.log(1.51)):
            self.assertEqual(sign([h, h+.01], h), 0)
            self.assertEqual(sign([h-.01, h], h), 0)
            self.assertEqual(sign([h+.01, h+.02], h), 1)
            self.assertEqual(sign([h-.02, h-.01], h), -1)
        self.assertIsNone(sign(None))
        self.assertIsNone(ci(.5, None, 0))
        self.assertEqual(pair_stats([]), (None, None, None, None))
        self.assertEqual(pair_stats([.5]), (.5, None, None, 0))

    def test_balanced(self):
        cells = {c: [-1, 0, 0, 1] for c in CELLS}
        for seeds, expected in (((2,), 12), ((3,), 12), (SEEDS, 24)):
            d, se, df = linear(cells, seeds=seeds, welch=True)
            self.assertEqual(d, 0)
            self.assertAlmostEqual(df, expected)
            self.assertAlmostEqual(se, math.sqrt((2/3)/(4*len(seeds))))
            self.assertEqual(linear(cells, seeds=seeds)[2], 24)
        sd, r, interval = spread(cells)
        self.assertEqual(sd["S"][1], 12)
        self.assertEqual(sd["R"][1], 12)
        self.assertEqual(r, 1.)
        self.assertAlmostEqual(interval[0] * interval[1], 1.)

    def test_unequal(self):
        cells = {c: [-1, 0, 0, 1] for c in CELLS}
        cells[2, 3, "R"] = [3, 4, 5]
        d, se, df = linear(cells)
        self.assertAlmostEqual(d, 1)
        self.assertEqual(df, 23)
        self.assertAlmostEqual(se * se, (16/23)*(7/4+1/3)/16)
        sd, r, limits = spread(cells)
        self.assertEqual(sd["R"][1], 11)
        self.assertAlmostEqual(r, math.sqrt(12/11))
        self.assertTrue(limits[0] < r < limits[1])
        self.assertEqual(linear(cells, squares=(2,), variance_squares=(2,))[2], 11)
        cells[2, 3, "R"] = []
        self.assertIsNone(linear(cells)[0])
        self.assertIsNone(linear(cells, seeds=(3,))[0])
        self.assertEqual(linear(cells, seeds=(2,)), (0, math.sqrt(1/6), 21))

    def test_zeros(self):
        cells = {c: [0]*4 for c in CELLS}
        self.assertIsNone(spread(cells)[1])
        self.assertIsNone(linear(cells, welch=True)[2])
        cells[2, 2, "R"] = [-1, 0, 0, 1]
        self.assertAlmostEqual(linear(cells, welch=True)[2], 6)
        self.assertIsNone(spread(cells)[2])
        self.assertEqual(pool({c: [0] for c in CELLS}, CELLS), (None, 0))

    def test_square(self):
        rs = [r for r in design() if r["square"] == 2]
        for subset, df in ((rs, 6), ([r for r in rs if not r["a2"]], 5)):
            ols = Square(subset, "y")
            self.assertEqual((ols.rank, ols.df), (10, df))
            self.assertAlmostEqual(ols.arms()[0], 4.5)
            self.assertAlmostEqual(ols.arms((2,))[0], 3.)
            self.assertAlmostEqual(ols.arms((3,))[0], 6.)
            self.assertAlmostEqual(ols.block(1, 0), 1.)
            self.assertAlmostEqual(ols.block(5, 4), 10.)
        self.assertIsNone(Square(rs[:4], "y").arms()[0])
        one = Square([r for r in rs if r["arm"] == "S"], "y")
        self.assertIsNone(one.arms()[0])
        random.Random(91).shuffle(rs)
        self.assertAlmostEqual(Square(rs, "y").arms()[0], 4.5)

    def test_intersection(self):
        p = {i: 100 for i in range(100)}
        q = {i: CAP if i < 50 else 200 for i in reversed(range(100))}
        n, out = common({"x": p, "y": q}, 2)
        self.assertEqual(n, 50)
        self.assertEqual(out, {"x": math.log(100), "y": math.log(200)})
        q[50] = CAP
        self.assertEqual(common({"x": p, "y": q}, 2), (49, {}))
        self.assertEqual(common({"x": p, "y": q}, 8), (None, {}))

    def test_timing(self):
        table = {i: {"timing_s/step": 100.} for i in range(1, 51)}
        self.assertIsNone(seconds(table, 41, 50, 50))
        table[50]["timing_s/save_checkpoint"] = 10
        self.assertEqual(seconds(table, 41, 50, 50), 99)
        table[41]["timing_s/step"] = 10000
        self.assertEqual(seconds(table, 41, 50, 50), 1089)
        self.assertIsNone(seconds(table, 3, 10, 10))
        self.assertEqual(seconds(table, 3, 10, 50), 100)
        table[50]["timing_s/save_checkpoint"] = 100
        self.assertIsNone(seconds(table, 21, 50, 50))
        del table[5]["timing_s/step"]
        self.assertIsNone(seconds(table, 3, 10, 50))
        self.assertEqual(seconds(table, 11, 20, 50), 100)

    def test_logs(self):
        values = {i: {"response_length/mean": i*i, "dapo/clipped_responses_accepted": i}
                  for i in (1, 2)}
        self.assertEqual(training(values, 1, 2), (math.log(2), math.log(2.5)))
        self.assertEqual(clip_share(values, 1, 2), 3/2048)
        values[2]["response_length/mean"] = 0
        self.assertIsNone(training(values, 1, 2)[0])

    def test_signal(self):
        self.assertEqual(group_values([(i, 1) for i in range(8)]), (0., 0., 1))
        group = [(CAP, -1), (CAP-2, 1)]*4
        c, b, z = group_values(group)
        self.assertAlmostEqual(c, -1/(math.sqrt(8/7)+1e-6))
        self.assertAlmostEqual(c, b)
        self.assertEqual(z, 0)

    def test_tokenizer(self):
        def fake(batch, **kwargs):
            self.assertIs(kwargs["add_special_tokens"], False)
            self.assertIs(kwargs["truncation"], False)
            self.assertIs(kwargs["padding"], False)
            return {"input_ids": [list(x) for x in batch]}
        self.assertEqual(count_tokens(fake, [{"output": "abc"}] * 500), [3]*500)


class StudyTests(unittest.TestCase):
    def setUp(self):
        from paired import indexed
        self.sk = []
        permutation = [6, 21, 8, 14, 7, 17, 10, 23, 18, 15, 11, 13, 19, 22, 20, 16, 9, 12]
        for s in range(4, 24):
            wave = 1 + permutation.index(s)//2 if s >= 6 else 0
            source = "old" if wave == 0 else ("archive" if wave <= 3 else "new")
            for arm in ("K", "S"):
                self.sk.append(dict(id=f"{arm}{s}", seed=s, arm=arm, wave=wave, design="SK",
                                    source=source, hardware="4090 24GB", L50=1000., early=.15,
                                    C=-100., valid=True, c_valid=True, save_freq=10 if s <= 5 else 50,
                                    path="/no-data"))
        self.pairs = indexed(self.sk)
        self.rs = design()
        for row in self.rs:
            row.update(early=.35 if row["arm"] == "R" else 1., design="RS", save_freq=50,
                       hardware="4090 24GB", path="/no-data", c_valid=False)

    def test_shifts(self):
        from paired import primary, checks
        main, details = primary(self.pairs)
        self.assertEqual(main["20"]["label"], "相等")
        self.assertEqual(main["18"]["label"], "相等")
        self.assertTrue(main["20"]["equiv"])
        self.assertEqual(set(main["wave"].keys()), set(range(1, 10)))
        self.assertEqual(main["source"]["new"]["n"], 12)
        self.assertEqual(main["A"]["serial"]["n"], 2)
        self.assertIsNone(main["A"]["serial"]["lo"])
        self.assertIsNotNone(main["A"]["split"]["hi"])
        self.pairs[4]["K"]["C"] = None
        main, details = primary(self.pairs)
        self.assertEqual(main["20"]["label"], "未定")
        self.assertIsNone(main["20"]["signal_shift"])
        self.assertEqual(main["20"]["n"], 20)
        self.assertEqual(main["18"]["label"], "相等")
        self.assertTrue(details["dependent_on_seeds45"])
        for r in self.sk:
            r["C"] = 0
        self.assertIsNone(checks(self.pairs)[1]["signal_ratio"])
        for r in self.sk:
            r["C"] = -100 if r["arm"] == "K" else 100
        self.assertIsNone(checks(self.pairs)[1]["signal_ratio"])
        self.assertTrue(checks(self.pairs)[1]["signal_shift"])
        for r in self.sk:
            r["C"] = -105 if r["arm"] == "K" else -100
            r["early"] = 0.
        ok, data, flags = checks(self.pairs)
        self.assertFalse(ok)
        self.assertIsNone(data["exposure_shift"])
        self.assertIsNone(data["exposure_ratio"])
        self.assertFalse(flags["signal"]["magnitude"])
        self.assertTrue(flags["signal"]["interval"])

    def test_missing_pairs(self):
        from paired import primary
        for s, arm in ((4, "K"), (7, "K"), (10, "S"), (23, "K")):
            self.pairs[s][arm].update(L50=None, valid=False, oom=True)
        result, notes = primary(self.pairs)
        self.assertEqual(result["20"]["n"], 16)
        self.assertEqual(result["18"]["n"], 15)
        self.assertIsNone(result["wave"][4])
        self.assertEqual(notes["wave_valid"][3], 1)
        self.assertEqual(len(notes["20"]["endpoints"]), 5)
        self.assertEqual(len(notes["18"]["endpoints"]), 4)
        self.assertAlmostEqual(notes["20"]["endpoints"]["4"]["mean"], 4*M/20)
        self.assertAlmostEqual(notes["20"]["directed_oom"]["mean"], 2*M/20)
        self.assertFalse(notes["20"]["stable_endpoints_only"])
        self.assertTrue(notes["18"]["oom_selection_warning"])
        for p in self.pairs.values():
            p["K"]["L50"] = 0
        result, notes = primary(self.pairs)
        self.assertIsNone(result["20"]["label"])
        self.assertIsNone(result["20"]["equiv"])
        self.assertIsNone(result["20"]["zero"])

    def test_rs(self):
        from replications import primary, means_analysis
        main, notes = primary(self.rs)
        self.assertFalse(main["early"]["q1s2"]["flag"])
        for row in self.rs:
            if row["arm"] == "S" and row["square"] == 1:
                row["early"] = 0.
            if row["arm"] == "R" and row["square"] == 2:
                row["early"] = .35001
        reduced, _ = primary(self.rs, omit=True)
        self.assertEqual(reduced["main"]["all"]["df"], 23)
        self.assertEqual(reduced["sd"]["dfR"], 11)
        self.assertEqual(reduced["sd"]["dfS"], 12)
        self.assertEqual(reduced["latin"]["q2"]["all"]["df"], 5)
        self.assertAlmostEqual(reduced["latin"]["q2"]["all"]["mean"], 4.5)
        self.assertNotAlmostEqual(reduced["main"]["q2"]["mean"], 4.5)
        self.assertIsNone(reduced["early"]["q1s2"]["ratio"])
        self.assertFalse(reduced["early"]["q1s2"]["flag"])
        self.assertTrue(reduced["early"]["q2s2"]["flag"])
        # Two gaps in one cell and one in another give six combinations.
        self.rs[0]["y"] = self.rs[7]["y"] = self.rs[1]["y"] = None
        main, notes = primary(self.rs)
        self.assertEqual(len(notes["bounded_missing"]), 6)
        self.assertTrue(all(case["main"]["all"]["df"] == 24 for case in notes["bounded_missing"]))
        for r in self.rs:
            if r["square"] == 1 and r["seed"] == 2 and r["arm"] == "R":
                r["y"] = None
        main, notes = primary(self.rs)
        self.assertIn("reason", notes["bounded_missing"])
        self.assertIsNone(main["reading"]["all"])
        self.assertIsNotNone(main["reading"]["s3"])
        inter = means_analysis(collect(self.rs, "y"), {}, require_all=True)
        self.assertIsNone(inter["s3"]["mean"])
        self.assertIsNotNone(inter["q1s3"])

    def test_mocked_study(self):
        from unittest.mock import patch
        import report
        import json
        rows = self.sk + self.rs
        # No fixture-derived outcomes should be used by the three separate phases.
        for row in rows:
            for key in ("L50", "y", "early", "C"):
                row.pop(key, None)
        manifest = {"runs": rows, "tokenizer": "/no-tokenizer"}
        table = {j: {"dapo/clipped_responses_accepted": 100, "response_length/mean": 50,
                     "timing_s/step": 31., "timing_s/save_checkpoint": 1. if j % 10 == 0 else 0.}
                 for j in range(1, 51)}
        with patch("raw.load_tokenizer", return_value=None) as tok, \
             patch("raw.metrics", return_value=table), \
             patch("raw.validation", return_value={i: CAP if i%2 else 70 for i in range(500)}) as val, \
             patch("raw.rollout", return_value={"c": -12.}) as roll, \
             patch("raw.seconds", wraps=seconds) as tm:
            result, notes = report.study(manifest, "primary")
            self.assertEqual(result["sk"]["20"]["label"], "相等")
            self.assertEqual(val.call_count, 72)
            self.assertEqual(roll.call_count, 400)
            self.assertEqual(tm.call_count, 0)
            json.dumps((result, notes), allow_nan=False)
            result, notes = report.study(manifest, "secondary")
            self.assertEqual(len(result), 8)
            self.assertEqual(notes["intersection_n"]["q1s3"], 250)
            self.assertEqual(notes["intersection_n"]["sk4"], 250)
            self.assertEqual(result["intersection"]["rs"]["all"]["mean"], 0)
            self.assertEqual(val.call_count, 72*4)
            self.assertEqual(roll.call_count, 400)
            self.assertEqual(tm.call_count, 0)
            json.dumps((result, notes), allow_nan=False)
            result, notes = report.study(manifest, "timing")
            self.assertEqual(len(result), 4)
            self.assertEqual(result["3_10"]["sk"][4], 0)
            self.assertEqual(tok.call_count, 2)
            self.assertEqual(val.call_count, 72*4)
            self.assertEqual(roll.call_count, 400)
            self.assertEqual(tm.call_count, 72*4)
            json.dumps((result, notes), allow_nan=False)

    def test_raw_aggregation(self):
        from unittest.mock import patch
        from pathlib import Path
        from raw import rollout
        rows = [{"uid": i, "score": score, "output": text}
                for i in range(128) for _ in range(4)
                for score, text in ((1, "a"), (-1, "aaa"))]
        random.Random(100).shuffle(rows)
        def fake(strings, **kwargs):
            return dict(input_ids=list(map(list, strings)))
        with patch("raw.read_lines", return_value=rows):
            data = rollout(Path("."), 1, fake)
        self.assertAlmostEqual(data["c"], -1/(math.sqrt(8/7)+1e-6))
        self.assertEqual(data["b"], 0)
        self.assertEqual(data["retok"], 2)
        self.assertEqual(data["zero"], 0)
