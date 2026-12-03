import unittest

import numpy as np

from pipelines.bevel_model import face_classes, match_surfaces
from pipelines.cad_registration import coarse_poses, register
from ui.cad_views import section_breaks


class CadRegistrationTest(unittest.TestCase):
    def test_measured_break_and_absent_root(self):
        x = np.linspace(-28,34,240)
        measured = np.minimum(0,1.5-x)
        breaks = section_breaks(x,measured)
        self.assertEqual(len(breaks),1)
        self.assertAlmostEqual(breaks[0][1],1.5)

    def test_confirmed_faces(self):
        p = np.array([[100,245,0],[100,285,-20],[100,-305,-45],
                      [-285,0,-20],[800,0,-45],[725,0,-20]],float)
        distances,faces = match_surfaces(p)
        np.testing.assert_allclose(distances,0)
        np.testing.assert_array_equal(faces,[207,429,367,175,345,301])
        np.testing.assert_array_equal(face_classes()[faces],[1,2,3,2,3,4])

    def test_insufficient_depth_retains_roi(self):
        valid = np.zeros((30,30),bool)
        trace = register(np.zeros((30,30,3)),valid,~valid)
        self.assertEqual(trace.stage,1)
        self.assertTrue(trace.issue)
        self.assertIsNone(trace.labels)

    def test_straight_strip_marks_ambiguous_pose(self):
        x,z = np.meshgrid(np.arange(150,450,2.),np.arange(230,306.))
        points = np.stack((x,z,1500+np.maximum(z-265,0)),axis=-1)
        valid = np.ones(z.shape,bool)
        result = register(points,valid,valid)
        self.assertEqual(result.stage,7)
        self.assertTrue(result.ambiguous)

    def test_partial_corner_coarse_alignment(self):
        x,z = np.meshgrid(np.arange(530,811,4),np.arange(100,310,4))
        t = np.maximum(x-760,z-265)
        visible = (t<=40)&((x>=725)|(z>=230))
        p = np.column_stack((x[visible],z[visible],-t[visible].clip(0,40)))
        # Local CAD axes X, Z, height correspond to camera X, Y, -Z.
        camera = p*[1,1,-1]+[0,0,1500]
        poses = coarse_poses(camera,np.array([670.,210.,1500.]),np.array([0.,0.,-1.]),
                             [np.array([1.,0.,0.])],2.)
        self.assertGreaterEqual(len(poses),2)
        self.assertLess(poses[0].score,3)
