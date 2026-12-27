"""Amendment 19 independent analyst B. One manifest and one phase per call."""
import os
import sys
import json
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""


def save(dest, data):
    tmp = dest.with_suffix(".part")
    tmp.write_text(json.dumps(data, allow_nan=False, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(dest)


def main(filename, outdir, phase):
    out = Path(outdir)
    out.mkdir(exist_ok=True, parents=True)
    if phase == "simulate":
        import checks
        import unittest
        suite = unittest.defaultTestLoader.loadTestsFromModule(checks)
        test = unittest.TextTestRunner(verbosity=2).run(suite)
        if not test.wasSuccessful():
            raise RuntimeError("B simulation tests failed")
        result = {"tests_passed": test.testsRun}
    else:
        manifest = json.loads(Path(filename).read_text())
        if phase == "history":
            from historical import history
            result = history(manifest, out)
        elif phase in ("primary", "secondary", "timing"):
            from report import study
            result, notes = study(manifest, phase)
            save(out / f"{phase}_notes.json", notes)
        else:
            raise ValueError("Invalid phase")
    save(out / f"{phase}.json", result)


if __name__ == "__main__":
    main(*sys.argv[1:])
