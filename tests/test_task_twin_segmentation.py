"""Segmentation fallback must retain candidates from later generic noun prompts."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from our_method.task_twin.common import RunDir
from our_method.task_twin.segment import segment_objects


class GenericCandidateTests(unittest.TestCase):
    def test_single_wrong_instance_is_rejected_and_alternative_is_verified(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rgb = np.full((32,32,3),120,np.uint8)
            image = root/'input.png'
            cv2.imwrite(str(image),rgb)
            wrong = np.zeros((32,32),bool);wrong[3:8,3:8] = True
            target = np.zeros_like(wrong);target[15:25,15:25] = True
            gpt = Mock(side_effect=[json.dumps({'assignments':{'target':-1}}),
                                    json.dumps({'prompts':['upright box']}),
                                    json.dumps({'assignments':{'target':0}})])
            gpt.version = 'test';gpt.VERSIONS = {'test':'unused'}
            obj = {'key':'target','name':'carton','sam3_prompt':'carton',
                   'description':'upright carton on the left'}
            initial = {('scene','carton'):(np.array([wrong]),np.array([.9]))}
            alternative = {('scene','upright box'):(np.array([target]),np.array([.8]))}
            with patch('our_method.task_twin.segment._sam3',side_effect=[initial,alternative]):
                masks = segment_objects(gpt,rgb,str(image),[obj],RunDir(temp))
            np.testing.assert_array_equal(masks['target'],target)
            self.assertEqual(gpt.call_count,3)

    def test_later_generic_prompt_contains_requested_instance(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rgb = np.full((32, 32, 3), 120, dtype=np.uint8)
            image = root / 'input.png'
            cv2.imwrite(str(image), rgb)
            wrong = np.zeros((32, 32), dtype=bool)
            wrong[3:8, 3:8] = True
            target = np.zeros_like(wrong)
            target[15:25, 15:25] = True
            results = {('scene', 'package'): (np.array([wrong]), np.array([.9])),
                       ('scene', 'container'): (np.array([target]), np.array([.8])),
                       ('scene', 'object'): (np.array([target]), np.array([.8]))}
            gpt = Mock(side_effect=[json.dumps({'prompts': ['gray carton']}),
                                    json.dumps({'assignments': {'target': 1}})])
            gpt.version = 'test'
            gpt.VERSIONS = {'test': 'unused'}
            obj = {'key': 'target', 'name': 'carton', 'sam3_prompt': 'purple carton',
                   'description': 'upright carton on the left'}
            with patch('our_method.task_twin.segment._sam3', side_effect=[{}, {}, results]):
                masks = segment_objects(gpt, rgb, str(image), [obj], RunDir(temp))
            np.testing.assert_array_equal(masks['target'], target)
            info = json.loads((root / 'segment/segment.json').read_text())['target']
            self.assertEqual(info['n_candidates'], 2)


if __name__ == '__main__':
    unittest.main()
