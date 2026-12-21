import json
import unittest

import numpy as np

import audit_cv as cv


class Evaluation(unittest.TestCase):
    def test_confusion_and_tied_auc(self):
        m = cv.metrics(np.array([1, 1, 0, 0, 0]), np.array([1, 0, 0, 0, 1]),
                       np.array([2, 1, 1, 0, 2]))
        self.assertEqual([m[k] for k in ("TP", "FP", "TN", "FN")], [1, 1, 2, 1])
        self.assertAlmostEqual(m["AUC"], 4 / 6)
        self.assertAlmostEqual(m["BA"], 100 * 7 / 12)
        self.assertEqual((m["Acc"], m["Precision"], m["Recall"], m["F1"]),
                         (60, 50, 50, 50))

    def test_single_class_rejected(self):
        with self.assertRaises(ValueError):
            cv.calibrate(np.array([0.2, 0.5]), np.array([1, 1]))
        with self.assertRaises(ValueError):
            cv.metrics(np.array([0]), np.array([0]), np.array([0.3]))

    def test_fold_both_endpoints(self):
        rows = cv.read_csv(cv.DATA / "predictions_RMFRD_eval_focusface.csv")
        groups = json.loads((cv.DATA / "content_groups.json").read_text())["RMFRD_eval"]
        seen = set()
        for tr, te in cv.split(rows, "Clean5", groups):
            self.assertFalse(seen.intersection(te))
            seen.update(te)
            for key in ("id", "path"):
                def values(indices):
                    return {rows[i][key + s] for i in indices for s in "12"}
                self.assertFalse(values(tr) & values(te))
            self.assertEqual(cv.overlap(rows, tr, te, groups)["Content"], 0)
            self.assertEqual({rows[i]["is_same"] for i in te}, {"0", "1"})
        self.assertEqual(len(seen), 578)

    def test_unordered_and_content_duplicates(self):
        rows = [dict(id1=i, id2=i, path1=i + "/a", path2=i + "/b") for i in "abcdef"]
        rows.append(dict(id1="a", id2="a", path1="a/b", path2="a/a"))
        pairs = cv.split(rows, "Clean5", [["b/b", "c/a"]])
        self.assertEqual(sorted(i for _, te in pairs for i in te), [0, 3, 4, 5])
