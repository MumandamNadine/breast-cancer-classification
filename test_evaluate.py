import unittest
import numpy as np
from evaluate import oversample, metrics

class EvaluationTests(unittest.TestCase):
    def test_equalizes_class_counts(self):
        x=np.arange(20).reshape(10,2).astype(float); y=np.array([0]*7+[1]*3)
        xx,yy=oversample(x,y)
        self.assertEqual(len(xx),14)
        self.assertEqual(np.bincount(yy).tolist(),[7,7])
        np.testing.assert_array_equal(xx[:10],x)
    def test_malignant_false_negative(self):
        m=metrics([0,0,1,1],[0,1,0,1],[.1,.7,.2,.9])
        self.assertEqual(m['fn'],1); self.assertEqual(m['malignant_recall'],.5)

if __name__=='__main__': unittest.main()
