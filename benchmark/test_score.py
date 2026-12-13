"""Analytical checks for pose metrics and reporting of missing trajectories."""
import unittest
from score import assessment, np, Rotation

def route(x, yaw=0):
    t=np.arange(len(x))*.066
    yaw=np.broadcast_to(yaw,t.shape)
    return np.c_[t,x,0*t,0*t,Rotation.from_euler('z',yaw,degrees=True).as_quat()]

class MetricTest(unittest.TestCase):
    def test_scale_not_fitted(self):
        truth=route(np.linspace(0,10,101))
        est=route(np.linspace(0,12,101))
        est[:,1:4]+=[2.,-1.,1.]
        r,_=assessment(truth,est)
        self.assertAlmostEqual(r['scale_pct'],20)
        self.assertAlmostEqual(r['end_m'],2)
    def test_rotation_across_pi(self):
        r,_=assessment(route(np.zeros(101),np.linspace(0,360,101)),route(np.zeros(101),np.linspace(75,430,101)))
        self.assertAlmostEqual(r['yaw_delta_error_deg'],-5)
        self.assertAlmostEqual(r['yaw_end_error_deg'],5)
    def test_no_tail_fill(self):
        t=route(np.linspace(0,10,101))
        r,_=assessment(t,t[:-40])
        self.assertNotIn('end_m',r)
        self.assertEqual(r['worst_missing_frames'],40)
        self.assertAlmostEqual(r['max_gap_s'],2.64)
    def test_middle_loss(self):
        t=route(np.linspace(0,10,101))
        r,_=assessment(t,np.r_[t[:10],t[-10:]])
        self.assertEqual(r['valid'],20)
        self.assertEqual(r['both_ends'],1)
        self.assertAlmostEqual(r['end_m'],0)
        self.assertAlmostEqual(r['max_gap_s'],.066*82)
    def test_sustained(self):
        t=route(np.linspace(0,10,101))
        e=t.copy();e[-16:,1]+=6
        self.assertFalse(assessment(t,e)[0]['sustained_5m'])
        e[-17,1]+=6
        self.assertTrue(assessment(t,e)[0]['sustained_5m'])
        self.assertFalse(assessment(t,np.delete(e,-9,axis=0))[0]['sustained_5m'])
    def test_no_guide_matches(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from unittest.mock import patch
        import score_guide
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            case=root/'guide'/'turn'
            case.mkdir(parents=True)
            (root/'tracks').mkdir()
            (case/'matches.csv').write_text('status,latency_ms\nwarmup,1\nlost,15\n')
            fake=(root,{'finish':15.,'start':5.},None,None)
            with patch.multiple(score_guide,ROOT=root,OUT=root,load_case=lambda *args:fake):
                row=score_guide.match_quality('turn')
                self.assertEqual((row['n'],row['matched'],row['goal']),(1,0,0))
                self.assertIsNone(row['median_m'])
    def test_no_frames(self):
        t=route(np.linspace(0,10,101))
        r,_=assessment(t,[])
        self.assertEqual(r['valid'],0)
        self.assertNotIn('end_m',r)

if __name__=='__main__':unittest.main()
