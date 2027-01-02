"""Check the published paired evidence without opening any private game archive."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from tune.results import results


@unittest.skipUnless(find_spec("numpy"), "bootstrap requires NumPy")
class PublishedResults(unittest.TestCase):
    def test_validation_and_preselection(self):
        reports = results(Path("bench/dev595-pairs.csv"))
        for key, wdl, lower in (
            (("retest", "S46", "R595"), (263, 61, 188), 0.5419921875),
            (("retest", "S58", "S46"), (211, 92, 209), 0.4697265625),
            (("retest", "S69", "S46"), (239, 81, 192), 0.5205078125),
            (("retest", "S70", "S46"), (250, 91, 171), 0.5517578125),
            (("retest", "S70", "R595"), (281, 66, 165), 0.5830078125),
            (("retest", "S71", "S46"), (226, 89, 197), 0.505859375),
            (("retest", "S92", "S70"), (198, 90, 224), 0.4443359375),
            (("retest", "S99", "S70"), (220, 94, 198), 0.4873046875),
            (("retest", "S122", "S70"), (210, 91, 211), 0.466796875),
            (("retest", "S133", "S70"), (226, 83, 203), 0.490234375),
            (("retest", "S134", "S70"), (224, 95, 193), 0.4970703125),
            (("retest", "S136", "S70"), (226, 89, 197), 0.498046875),
            (("retest", "S142", "S70"), (222, 86, 204), 0.486328125),
            (("retest", "S156", "S70"), (255, 70, 187), 0.53515625),
            (("retest", "S156", "R595"), (278, 89, 145), 0.5986328125),
            (("retest", "S157", "S156"), (224, 90, 198), 0.49609375),
            (("retest", "S163", "S156"), (213, 91, 208), 0.474609375),
            (("retest", "S165", "S156"), (232, 86, 194), 0.505859375),
            (("retest", "S168", "S156"), (204, 102, 206), 0.4677734375),
            (("retest", "S174", "S156"), (232, 84, 196), 0.5048828125),
            (("retest", "S182", "S156"), (223, 99, 190), 0.501953125),
            (("smoke", "AdaptiveTime", "S156"), (47, 34, 47), 0.4453125),
            (("retest", "S195", "S156"), (214, 92, 206), 0.4765625),
            (("retest", "S216", "S156"), (210, 86, 216), 0.462890625),
            (("retest", "S220", "S156"), (225, 79, 208), 0.484375),
            (("retest", "S222", "S156"), (225, 92, 195), 0.498046875),
            (("retest", "S225", "S156"), (240, 94, 178), 0.530224609375),
            (("retest", "S225", "R595"), (313, 76, 123), 0.6552734375),
            (("retest", "S244", "R595"), (360, 49, 103), 0.72265625),
            (("retest", "S266", "R595"), (353, 66, 93), 0.7236328125),
            (("retest", "S259", "R595"), (301, 84, 127), 0.6376953125),
            (("retest", "S231", "S225"), (224, 91, 197), 0.49609375),
            (("retest", "S233", "S225"), (211, 95, 206), 0.474609375),
            (("retest", "S243", "S225"), (230, 96, 186), 0.5126953125),
            (("retest", "S244", "S225"), (245, 106, 161), 0.5517578125),
            (("retest", "S246", "S244"), (210, 99, 203), 0.474609375),
            (("retest", "S247", "S244"), (205, 99, 208), 0.4658203125),
            (("retest", "S253", "S225"), (245, 73, 194), 0.5166015625),
            (("retest", "S259", "S225"), (241, 100, 171), 0.5361328125),
            (("retest", "S266", "S259"), (236, 91, 185), 0.5205078125),
            (("retest", "S268", "S259"), (201, 89, 222), 0.447265625),
            (("retest", "S307", "S259"), (196, 101, 215), 0.44921875),
            (("smoke", "NativeS70", "S70"), (55, 27, 46), 0.4765625),
            (("smoke", "FastReply", "S70"), (48, 23, 57), 0.4140625),
            (("smoke", "S46", "R595"), (58, 28, 42), 0.50390625),
            (("pre", "S46", "R595"), (237, 100, 175), 0.53125),
            (("pre", "S70", "S46"), (221, 110, 181), 0.509765625),
            (("pre", "S99", "S70"), (210, 98, 204), 0.474609375),
            (("pre", "S134", "S70"), (218, 109, 185), 0.501953125),
            (("confirm", "S134", "S70"), (189, 122, 201), 0.45703125),
            (("pre", "S244", "S225"), (191, 164, 157), 0.5048828125),
            (("confirm", "S244", "S225"), (202, 137, 173), 0.4990234375),
            (("pre", "S231", "S225"), (178, 138, 196), 0.455078125),
            (("confirm", "S231", "S225"), (197, 142, 173), 0.494140625),
            (("pre", "S246", "S244"), (172, 165, 175), 0.4658203125),
            (("confirm", "S246", "S244"), (200, 154, 158), 0.5107421875),
            (("pre", "S259", "S225"), (212, 135, 165), 0.5166015625),
            (("confirm", "S259", "S225"), (213, 135, 164), 0.517578125),
            (("pre", "S266", "S259"), (173, 152, 187), 0.4599609375),
            (("confirm", "S266", "S259"), (194, 139, 179), 0.486328125),
            (("pre", "S225", "S156"), (215, 126, 171), 0.5126953125),
            (("confirm", "S225", "S156"), (205, 134, 173), 0.501953125),
            (("pre", "S220", "S156"), (203, 127, 182), 0.490234375),
            (("confirm", "S220", "S156"), (206, 108, 198), 0.4755859375),
            (("pre", "S195", "S156"), (203, 114, 195), 0.478515625),
            (("confirm", "S195", "S156"), (187, 120, 205), 0.453125),
            (("pre", "S182", "S156"), (215, 134, 163), 0.5234375),
            (("confirm", "S182", "S156"), (192, 144, 176), 0.4873046875),
            (("pre", "S174", "S156"), (221, 109, 182), 0.509765625),
            (("confirm", "S174", "S156"), (195, 123, 194), 0.470703125),
            (("pre", "S165", "S156"), (192, 142, 178), 0.4853515625),
            (("confirm", "S165", "S156"), (178, 146, 188), 0.4609375),
            (("pre", "S157", "S156"), (202, 135, 175), 0.4970703125),
            (("confirm", "S157", "S156"), (193, 136, 183), 0.48046875),
            (("pre", "S156", "S70"), (231, 102, 179), 0.521484375),
            (("confirm", "S156", "S70"), (230, 113, 169), 0.529296875),
            (("pre", "S142", "S70"), (206, 122, 184), 0.490234375),
            (("confirm", "S142", "S70"), (210, 105, 197), 0.4833984375),
            (("confirm", "S99", "S70"), (200, 124, 188), 0.482421875),
            (("confirm", "S46", "R595"), (248, 98, 166), 0.5498046875),
            (("confirm", "S70", "S46"), (229, 120, 163), 0.5341796875),
            (("ablate", "S46", "Control"), (194, 114, 204), 0.4619140625),
        ):
            r = reports[key]
            self.assertEqual((r["w"], r["d"], r["l"]), wdl)
            self.assertEqual(r["lower95"], lower)
            self.assertEqual((r["red"] + r["black"]) / 2, r["score"])
        self.assertEqual(reports["retest", "S46", "R595"]["black"], 0.5)
        self.assertEqual(
            reports["target", "S46", "R595"],
            dict(mean=0.01171875, low=-0.044921875, high=0.068359375),
        )
        s70 = reports["target", "S70", "Pikafish300"]
        self.assertEqual((s70["w"], s70["d"], s70["l"]), (320, 41, 151))
        self.assertEqual(
            reports["target", "S70", "S46"],
            dict(mean=0.056640625, low=0.009765625, high=0.103515625),
        )
        self.assertEqual(
            reports["target", "S70", "R595"],
            dict(mean=0.068359375, low=0.0146484375, high=0.123046875),
        )

        s156 = reports["target", "S156", "Pikafish300"]
        self.assertEqual((s156["w"], s156["d"], s156["l"]), (343, 42, 127))
        for opponent, mean, lo, hi in (
            ("S70", 0.0458984375, -0.0029296875, 0.095703125),
            ("S46", 0.1025390625, 0.0546875, 0.150390625),
            ("R595", 0.1142578125, 0.0625, 0.1650390625),
        ):
            self.assertEqual(
                reports["target", "S156", opponent], dict(mean=mean, low=lo, high=hi)
            )

        s225 = reports["target", "S225", "Pikafish300"]
        self.assertEqual((s225["w"], s225["d"], s225["l"]), (354, 54, 104))
        for opponent, mean, lo, hi in (
            ("S156", 0.033203125, -0.0166015625, 0.08203125),
            ("S70", 0.0791015625, 0.0263671875, 0.130859375),
            ("S46", 0.1357421875, 0.0849609375, 0.1865234375),
            ("R595", 0.1474609375, 0.09765625, 0.1982421875),
        ):
            self.assertEqual(
                reports["target", "S225", opponent], dict(mean=mean, low=lo, high=hi)
            )

        s244 = reports["target", "S244", "Pikafish300"]
        self.assertEqual((s244["w"], s244["d"], s244["l"]), (336, 56, 120))
        for opponent, mean, lo, hi in (
            ("S225", -0.033203125, -0.0830078125, 0.0166015625),
            ("S156", 0.0, -0.048828125, 0.048828125),
            ("S70", 0.0458984375, -0.0068359375, 0.09765625),
            ("S46", 0.1025390625, 0.0537109375, 0.1513671875),
            ("R595", 0.1142578125, 0.060546875, 0.16796875),
        ):
            self.assertEqual(
                reports["target", "S244", opponent], dict(mean=mean, low=lo, high=hi)
            )

        s259 = reports["target", "S259", "Pikafish300"]
        self.assertEqual((s259["w"], s259["d"], s259["l"]), (321, 62, 129))
        for opponent, mean, lo, hi in (
            ("S225", -0.056640625, -0.109375, -0.00390625),
            ("S244", -0.0234375, -0.076171875, 0.0283203125),
            ("S156", -0.0234375, -0.0751953125, 0.0283203125),
            ("S70", 0.0224609375, -0.029321289062499978, 0.0751953125),
            ("S46", 0.0791015625, 0.0224609375, 0.1357421875),
            ("R595", 0.0908203125, 0.0380859375, 0.142578125),
        ):
            self.assertEqual(
                reports["target", "S259", opponent], dict(mean=mean, low=lo, high=hi)
            )

        s266 = reports["target", "S266", "Pikafish300"]
        self.assertEqual((s266["w"], s266["d"], s266["l"]), (359, 50, 103))
        for opponent, mean, lo, hi in (
            ("S259", 0.0625, 0.0146484375, 0.1103515625),
            ("S225", 0.005859375, -0.041015625, 0.0537109375),
            ("S244", 0.0390625, -0.01171875, 0.0888671875),
            ("S156", 0.0390625, -0.0078125, 0.0859375),
            ("S70", 0.0849609375, 0.037109375, 0.1337890625),
            ("S46", 0.1416015625, 0.091796875, 0.19140625),
            ("R595", 0.1533203125, 0.099609375, 0.2060546875),
        ):
            self.assertEqual(
                reports["target", "S266", opponent], dict(mean=mean, low=lo, high=hi)
            )

    def test_external_alignment_and_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.csv"
            header = "stage,player,opponent,seed,piece,red,black\n"
            a = [f"target,S46,Pikafish300,{i},P,1,0.5\n" for i in range(256)]
            b = [f"target,R595,Pikafish300,{i},P,0,0.5\n" for i in range(256)]
            c = [f"target,S70,Pikafish300,{i},P,1,1\n" for i in range(256)]
            d = [f"target,S156,Pikafish300,{i},P,0.5,0.5\n" for i in range(256)]
            e = [f"target,S225,Pikafish300,{i},P,1,0.5\n" for i in range(256)]
            f = [f"target,S244,Pikafish300,{i},P,1,1\n" for i in range(256)]
            g = [f"target,S259,Pikafish300,{i},P,0,1\n" for i in range(256)]
            path.write_text(header + "".join(a + b))
            self.assertEqual(
                results(path)["target", "S46", "R595"],
                dict(mean=0.5, low=0.5, high=0.5),
            )
            path.write_text(header + "".join(c + a + b))
            reports = results(path)
            self.assertEqual(reports["target", "S70", "S46"]["mean"], 0.25)
            self.assertEqual(reports["target", "S70", "R595"]["mean"], 0.75)
            path.write_text(header + "".join(d + a + b + c))
            reports = results(path)
            for opponent, mean in (("S70", -0.5), ("S46", -0.25), ("R595", 0.25)):
                self.assertEqual(reports["target", "S156", opponent]["mean"], mean)
            path.write_text(header + "".join(e + d + a + b + c))
            reports = results(path)
            self.assertEqual(reports["target", "S225", "S156"]["mean"], 0.25)
            self.assertEqual(reports["target", "S225", "S70"]["mean"], -0.25)
            self.assertEqual(reports["target", "S225", "S46"]["mean"], 0)
            self.assertEqual(reports["target", "S225", "R595"]["mean"], 0.5)
            path.write_text(header + "".join(f + a + b + c + d + e))
            reports = results(path)
            for opponent, mean in (
                ("S225", 0.25),
                ("S156", 0.5),
                ("S70", 0),
                ("S46", 0.25),
                ("R595", 0.75),
            ):
                self.assertEqual(reports["target", "S244", opponent]["mean"], mean)
            path.write_text(header + "".join(g + a + b + c + d + e + f))
            reports = results(path)
            for opponent, mean in (
                ("S244", -0.5),
                ("S225", -0.25),
                ("S156", 0),
                ("S70", -0.5),
                ("S46", -0.25),
                ("R595", 0.25),
            ):
                self.assertEqual(reports["target", "S259", opponent]["mean"], mean)
            h = [f"target,S266,Pikafish300,{i},P,0.5,1\n" for i in range(256)]
            path.write_text(header + "".join(h + a + b + c + d + e + f + g))
            reports = results(path)
            self.assertEqual(reports["target", "S266", "S259"]["mean"], 0.25)
            self.assertEqual(reports["target", "S266", "S225"]["mean"], 0)
            for rows, error in (
                (a + b + c + d + e + f + h, "unpaired"),
                (a + b + c + d + e + f + g + h[::-1], "unpaired"),
                (a + b + c + d + e + f + g + h[:-1], "incomplete"),
                (a + b + c + d + e + g, "unpaired"),
                (a + b + c + d + e + f + g[::-1], "unpaired"),
                (a + b + c + d + e + f + g[:-1], "incomplete"),
                (a + b + c + d + f, "unpaired"),
                (a + b + c + d + e + f[::-1], "unpaired"),
                (a + b + c + d + e + f[:-1], "incomplete"),
                (a + b + c + e, "unpaired"),
                (a + b + c + d + e[::-1], "unpaired"),
                (a + b + c + d + e[:-1], "incomplete"),
                (a + b + d, "unpaired"),
                (a + b + c + d[::-1], "unpaired"),
                (a + b + c + d[:-1], "incomplete"),
                (a + b[::-1], "unpaired"),
                (a + b + c[::-1], "unpaired"),
                (a + b[:-1], "incomplete"),
                (a[1:] + a[1:2] + b, "duplicate"),
                (a + [b[0].replace("0.5", "0.8")] + b[1:], "invalid game"),
            ):
                path.write_text(header + "".join(rows))
                with self.subTest(error=error), self.assertRaisesRegex(
                    ValueError, error
                ):
                    results(path)
