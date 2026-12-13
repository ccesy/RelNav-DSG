"""Check both navigation worlds against their source geometry without Gazebo."""
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

from fast_world import can_merge, compile_world


SITE = Path(__file__).resolve().parents[1]


class WorldTest(unittest.TestCase):
    def test_unsupported_models_remain_separate(self):
        for child in ('<pose>1 0 0 0 0 0</pose>', '<plugin name="custom"/>'):
            model = ET.fromstring(f'''<model name="wall"><static>true</static>
                <pose>0 0 0 0 0 0</pose><link name="body"><visual name="visual">
                {child}<geometry><box/></geometry></visual></link></model>''')
            self.assertFalse(can_merge(model))

    def test_geometry_and_props(self):
        for path in (SITE / 'worlds').glob('indoor_site*.sdf'):
            with self.subTest(path=path):
                source = ET.parse(path).find('world')
                fast = compile_world(path).find('world')
                self.assertEqual(ET.tostring(fast.find('physics')), ET.tostring(source.find('physics')))
                body = fast.find("model[@name='indoor_static_geometry']/link")
                shapes = {(s.tag, s.get('name')): s for s in body}
                self.assertEqual(len(shapes), len(body))
                for model in source.findall('model'):
                    name = model.get('name')
                    if not can_merge(model):
                        self.assertEqual(ET.tostring(fast.find(f"model[@name='{name}']")),
                                         ET.tostring(model))
                        continue
                    for original in model.find('link'):
                        new = shapes.pop((original.tag, name + '_' + original.get('name')))
                        self.assertEqual(new.findtext('pose'), model.findtext('pose'))
                        new.remove(new.find('pose'))
                        new.set('name', original.get('name'))
                        self.assertEqual(ET.tostring(new), ET.tostring(original))
                self.assertFalse(shapes)
                for inc in source.findall('include'):
                    name = inc.findtext('name')
                    uri = inc.findtext('uri')
                    if 'ms_ycb_' not in uri:
                        self.assertIn(ET.tostring(inc), [ET.tostring(i) for i in fast.findall('include')])
                        continue
                    old = ET.parse(path.parent / uri).find('model')
                    new = fast.find(f"model[@name='{name}']")
                    self.assertEqual(new.findtext('static'), 'false')
                    self.assertEqual(new.findtext('pose'), inc.findtext('pose'))
                    for tag in ('visual', 'inertial', 'velocity_decay', 'collision/surface'):
                        self.assertEqual(ET.tostring(new.find('link/' + tag)),
                                         ET.tostring(old.find('link/' + tag)))
                    self.assertEqual(len(new.findall('link/collision')), 1)
                    self.assertIsNotNone(new.find('link/collision/geometry/box'))


if __name__ == '__main__':
    unittest.main()
