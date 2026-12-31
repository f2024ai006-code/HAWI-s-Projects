"""Run python test_week3.py. The data-free checks need only numpy, pandas and Pillow."""
import importlib.util
import json
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

path = Path(__file__).with_name("02_proposed_model.py")
spec = importlib.util.spec_from_file_location("week3", path)
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)


class CheckWeek3(unittest.TestCase):
    def test_tie_break(self):
        records = [dict(val=dict(f1=f,loss=l)) for f,l in [(0.4,.05),(.8,.7),(.8,.6),(.8,.6)]]
        self.assertEqual(w.choose(records), 2)

    def test_unpredicted_class_macro(self):
        values, matrix, pc = w.metrics([0,0,1,1,2], [0,0,0,1,1], 3)
        np.testing.assert_array_equal(matrix, [[2,0,0],[1,1,0],[0,1,0]])
        self.assertAlmostEqual(values["accuracy"], .6)
        self.assertAlmostEqual(values["precision"], (2/3+1/2)/3)
        self.assertAlmostEqual(values["recall"], .5)
        self.assertAlmostEqual(values["f1"], (.8+.5)/3)
        self.assertEqual(pc[1][-1], 0)

    def test_nested_and_training_only(self):
        n = 177
        df = pd.DataFrame({"split":["train"]*n+["val","test"],
                           "y":[0]*51+[1]*75+[2]*51+[0,1]})
        d = w.subsets(df, 1)
        for pct, ids in d.items():
            self.assertEqual(len(ids), round(n*pct/100))
            self.assertEqual(set(df.loc[ids,"split"]), {"train"})
            self.assertEqual(set(df.loc[ids,"y"]), {0,1,2})
            np.testing.assert_array_equal(ids, w.subsets(df, 1)[pct])
        for a,b in zip(w.FRACTIONS, w.FRACTIONS[1:]):
            self.assertLess(set(d[a]), set(d[b]))
        self.assertNotEqual(set(d[25]),set(w.subsets(df, 2)[25]))

    def test_sd(self):
        self.assertEqual(w.plusminus([.75,.5,1.]),"0.7500 ± 0.2500")

    def test_grid(self):
        self.assertEqual(len(set(w.GRID)), 4)
        self.assertEqual(w.SEEDS, (1,2,3))

    def test_notebook_matches_source(self):
        nb = json.loads(path.with_suffix(".ipynb").read_text(encoding="utf8"))
        source = path.read_text(encoding="utf8").split("if __name__ ==")[0]
        joined = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code")
        for line in source.splitlines():
            if line.strip():
                self.assertIn(line, joined)
        compile(joined, "02_proposed_model.ipynb", "exec")

    def test_reject_invalid_prediction(self):
        with self.assertRaises(ValueError):
            w.metrics([0,1], [1,2], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
