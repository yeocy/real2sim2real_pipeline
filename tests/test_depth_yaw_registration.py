"""Recover a nonzero yaw from synthetic depth without VLM angles or changing scale/height."""
import unittest
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from our_method.pipeline.depth_yaw_registration import fit_depth_yaw
from our_method.utils.sam3d_pose_alignment import CropRenderer


class DepthYawTests(unittest.TestCase):
    def test_recovers_vertical_yaw_from_depth(self):
        mesh = trimesh.creation.box(extents=[.08,.16,.12])
        vertices,faces = np.asarray(mesh.vertices),np.asarray(mesh.faces)
        K = np.array([[100.,0,48],[0,100.,48],[0,0,1.]])
        cam = [[0,-.5,.5],Rotation.from_euler('x',45,degrees=True).as_quat().tolist()]
        info = {'intrinsics':{'matrix':K},'camera':{'position':cam[0],'orientation':cam[1]}}
        rgb = np.zeros((96,96,3),np.uint8)
        rd = CropRenderer(vertices,faces,None,None,np.ones((96,96)),info,rgb,np.ones((96,96),bool))
        rendered = rd.render(np.radians(35),np.array([0,0,.06]))
        depth = np.where(rendered['hit'],rendered['depth'],2.).reshape(96,96)
        mask = rendered['hit'].reshape(96,96)
        pose = np.eye(4);pose[2,3]=.06
        fitted,report = fit_depth_yaw(vertices,faces,None,None,depth,K,cam,rgb,mask,pose,yaw_steps=36,xy_slack=.005)
        # A plain cuboid is indistinguishable after a 180-degree turn.
        error = abs((report['yaw_delta_deg']-35+90)%180-90)
        self.assertLess(error,3.)
        self.assertAlmostEqual(fitted[2,3],.06)
        np.testing.assert_allclose(fitted[:3,:3]@fitted[:3,:3].T,np.eye(3),atol=1e-8)
        np.testing.assert_allclose(fitted[:3,:3][2], [0,0,1],atol=1e-8)
        self.assertFalse(report['vlm_yaw_used'])
        self.assertFalse(report['scale_changed'])
