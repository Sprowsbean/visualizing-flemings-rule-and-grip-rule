"""
Checks the finger templates written into app/viewer.html by
tools/make_pose_templates.py: every templated finger must be curled
(its tip closer to the wrist than its middle joint), and each state must
template exactly the fingers its rule defines.

Run from the project folder: python -m unittest discover -s tests -v
"""

import json
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIP_PIP = {8: 6, 12: 10, 16: 14, 20: 18}


def load_templates():
    html = open(os.path.join(ROOT, "app", "viewer.html"), encoding="utf-8").read()
    block = re.search(r"// <pose-templates>\n(.*?)\n// </pose-templates>", html, re.S).group(1)
    body = block.split("=", 1)[1].strip().rstrip(";")
    body = re.sub(r"//[^\n]*", "", body)                 # drop comments
    body = re.sub(r"(\d+):", r'"\1":', body)             # JS object keys -> JSON
    body = re.sub(r",\s*([}\]])", r"\1", body)           # trailing commas
    return {int(s): {int(j): v for j, v in t.items()} for s, t in json.loads(body).items()}


class PoseTemplateTest(unittest.TestCase):
    def setUp(self):
        self.t = load_templates()

    def test_each_state_templates_its_own_fingers(self):
        self.assertEqual(sorted(self.t[1]), [14, 15, 16, 18, 19, 20])                    # ring, pinky
        self.assertEqual(sorted(self.t[2]), [6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20])  # four fingers

    def test_no_knuckle_or_thumb_is_templated(self):
        for joints in self.t.values():
            for j in (0, 1, 2, 3, 4, 5, 9, 13, 17):
                self.assertNotIn(j, joints)

    def test_templated_fingers_are_curled(self):
        norm = lambda v: sum(c * c for c in v) ** 0.5
        for state, joints in self.t.items():
            for tip, pip in TIP_PIP.items():
                if tip in joints:
                    self.assertLess(norm(joints[tip]), norm(joints[pip]), f"state {state}, finger tip {tip}")


if __name__ == "__main__":
    unittest.main()
