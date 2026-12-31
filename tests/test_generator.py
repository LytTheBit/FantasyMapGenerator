"""Quick checks. Run from the project folder: python -m unittest"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from mapgen.biomes import ID
from mapgen.config import load_config
from mapgen.detail import Detail
from mapgen.world import build_world

ROOT = Path(__file__).resolve().parent.parent


class GeneratorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        mask = Image.new("L", (400, 200), 255)
        ImageDraw.Draw(mask).ellipse([100, 50, 300, 150], fill=0)
        mask.save(Path(cls.tmp.name) / "mask.png")
        cls.cfg = load_config(ROOT / "config.json")
        cls.cfg.update(land_mask=str(Path(cls.tmp.name) / "mask.png"), width=400,
                       mountain_mask=None, paint_mask=None)
        cls.world = cls.build(cls.cfg)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @staticmethod
    def build(cfg, folder=None):
        return build_world(cfg, log=lambda _: None, folder=folder)

    def paint(self, color, shape, box, width=0):
        img = Image.new("RGBA", (400, 200))
        getattr(ImageDraw.Draw(img), shape)(box, fill=color, **({"width": width} if width else {}))
        path = Path(self.tmp.name) / "paint.png"
        img.save(path)
        return dict(self.cfg, paint_mask=str(path))

    def test_same_seed_same_world(self):
        again = self.build(self.cfg)
        np.testing.assert_array_equal(self.world["biomes"], again["biomes"])

    def test_other_seed_other_world(self):
        other = self.build(dict(self.cfg, seed=self.cfg["seed"] + 1))
        self.assertFalse(np.array_equal(self.world["elev"], other["elev"]))

    def test_pack_ice_at_both_poles(self):
        for row in (0, -1):
            self.assertTrue((self.world["biomes"][row] == ID["ice"]).all())

    def test_tiles_have_no_seams(self):
        detail = Detail(self.world, self.cfg)
        y, x = np.mgrid[80:120, 100:180].astype(np.float32)
        whole = detail.shape(x, y, 0.1)[2]
        half = detail.shape(x[:, 40:], y[:, 40:], 0.1)[2]
        np.testing.assert_allclose(whole[:, 40:], half, atol=1e-5)

    def test_painted_mountain(self):
        world = self.build(self.paint((255, 0, 0, 255), "line", [160, 100, 240, 100], 6))
        self.assertGreater(world["elev"][100, 180:220].mean(), 0.5)

    def test_painted_biome(self):
        world = self.build(self.paint((255, 255, 0, 255), "rectangle", [170, 80, 230, 120]))
        patch = world["biomes"][90:110, 185:215]
        self.assertGreater(np.isin(patch, [ID["desert"], ID["mountain"], ID["lake"]]).mean(), 0.9)

    def test_painted_river_reaches_the_sea(self):
        world = self.build(self.paint((0, 0, 255, 255), "line", [200, 100, 310, 100], 2))
        elev = world["elev"][100, 205:295]
        self.assertLess(elev[-1], elev[0])

    def test_cache_returns_the_same_world(self):
        folder = Path(self.tmp.name) / "out"
        first = self.build(self.cfg, folder)
        second = self.build(self.cfg, folder)
        np.testing.assert_array_equal(first["rivers"], second["rivers"])


if __name__ == "__main__":
    unittest.main()
