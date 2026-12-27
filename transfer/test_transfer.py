"""Run with python3 -m unittest discover -s transfer."""
import csv
import hashlib
import json
import statistics
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import replay
from anvil import score
from calibrate import simulate
from freeze import freeze


class Historical(unittest.TestCase):
    def test_grid_and_winners(self):
        rows=replay.replay()
        self.assertEqual(len(rows),168)
        s={r["method"]:r for r in replay.summarize(rows) if r["size"]=="pooled"}
        self.assertEqual([s[k]["hits"] for k in ("sync","transfer","forecast","oracle")],[17,28,21,42])
        self.assertAlmostEqual(s["forecast"]["saving_pct"],.43995155,6)
        self.assertAlmostEqual(s["transfer"]["realized_gpu_saving_pct"],1.08836109,6)
        self.assertEqual(s["forecast"]["val_loss_gt_1pp"],1)
        self.assertTrue(all(r["regret_pct"]>=0 for r in rows))

    def test_source_and_prediction_are_independent(self):
        p={"sync":4,"tail":3,"sorted":1}
        s={"sync":2,"tail":1,"sorted":9}
        self.assertEqual(replay.choose(p,s),{"sync":"sync","transfer":"tail","forecast":"sorted"})
        self.assertRaises(ValueError,replay.groups,[],"time")

    def test_calibration_grid(self):
        for z,e in zip(replay.SIZES,[8.59352,13.68987]):
            rows=list(simulate(z))
            self.assertEqual(len(rows),7)
            self.assertTrue(all(r["heldout_configs"]==54 for r in rows))
            self.assertAlmostEqual(rows[1]["mape"],e,4)
            self.assertTrue(all(r["hits"]==rows[0]["hits"] for r in rows if r["method"]=="scalar"))

    def test_measured_denominator(self):
        with (replay.DATA/"ablation_dedicated_pairs.csv").open() as f:
            err=[abs(float(r["that_excl"])/float(r["t_excl"])-1) for r in csv.DictReader(f)]
        h=json.loads((replay.DATA/"ablation_dedicated.json").read_text())["host_correction"]
        self.assertEqual(len(err),12)
        self.assertAlmostEqual(h["mape_before"],statistics.mean(err))
        self.assertAlmostEqual(h["max_before"],max(err))
        self.assertEqual(round(100*h["mape_before"],1),6.3)

    def test_frozen_targets(self):
        blob=(replay.ROOT/"protocol.json").read_bytes()
        self.assertEqual(hashlib.sha256(blob).hexdigest(),(replay.ROOT/"protocol.sha256").read_text().split()[0])
        self.assertEqual(freeze(replay.DATA),json.loads(blob))
        self.assertEqual(json.loads(blob)["targets"]["8b-4gpu"]["choice"],"tail")


class Prospective(unittest.TestCase):
    def test_partial_metrics(self):
        with TemporaryDirectory() as d:
            f=Path(d)/"GRPO"/"test"/"metrics.x.jsonl"
            f.parent.mkdir(parents=True)
            row={"step":5,"logged_at_epoch":110,"allocation_start_epoch":100,
                 "data":{"timing_s/gen":8,"timing_s/step":22,"timing_s/save_checkpoint":2,
                         "timing_s/update_actor":11,"tokens/attempted_response":100,
                         "tokens/accepted_response":82,"val-core/math_rl/MATH/acc/mean@1":.65}}
            f.write_text(json.dumps(row)+"\n"+'{"step":')
            series,acc,clock=score.read_metrics(Path(d))
            self.assertEqual(series[5]["other_s"],1)
            self.assertEqual(acc[5],.65)
            self.assertEqual(clock,(110,100))
            self.assertIsNone(score.window(series,3,5))

    def test_incomplete_and_charged(self):
        target=freeze(replay.DATA)["targets"]["8b-4gpu"]
        group={}
        for sch,p in target["predictions"].items():
            group[sch]=dict(series={i:p for i in range(1,11)},early=p,complete=True,
                            gpu_h=10 if sch=="tail" else 11,accuracy=.75,pilot_h=1)
        self.assertEqual(score.outcome({},target)["comparison"],"incomplete")
        result=score.outcome(group,target)
        self.assertTrue(result["quality_pass"])
        self.assertGreater(result["selected_saving_pct"],0)
        self.assertEqual(result["pilot"]["phase"]["charged_gpu_h"],12)
        self.assertLess(result["pilot"]["phase"]["net_vs_sync_pct"],0)
        group["tail"]["accuracy"]=.73
        self.assertFalse(score.outcome(group,target)["quality_pass"])
        group["tail"]["complete"]=False
        self.assertEqual(score.outcome(group,target)["comparison"],"incomplete")


if __name__=="__main__":
    unittest.main()
