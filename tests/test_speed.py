import unittest
from pathlib import Path
from unittest.mock import patch

from tune import speed


class BinarySpeed(unittest.TestCase):
    output = (
        b"uciok\nreadyok\n"
        b"info depth 6 multipv 1 score cp 23 nodes 32000 pv b2e2 b7e7\n"
        b"info string qnodes 25000 hints 451\n"
        b"bestmove b2e2\n"
    )

    def test_reject_short_or_broken_search(self):
        speed.validate(self.output, 1)
        for broken in [
            self.output.replace(b"32000", b"31999"),
            self.output.replace(b"b2e2", b"0000"),
            self.output + b"CRITICAL ERROR illegal move\n",
            self.output + self.output,
        ]:
            with self.assertRaises(ValueError):
                speed.validate(broken, 1)

    @patch.dict(speed.SIZES, speed=1)
    @patch("tune.speed.subprocess.run")
    @patch("tune.speed.cpu", side_effect=range(16))
    def test_order_and_comparison(self, unused, run):
        from subprocess import CompletedProcess

        a, b = Path("before"), Path("after")
        report = CompletedProcess([], 0, stdout=self.output)
        run.return_value = report
        result = speed.compare(a, b, None, b"")
        self.assertEqual(result["change"], 0)
        self.assertEqual(
            [c.args[0] for c in run.call_args_list],
            [[str(v.resolve())] for v in (a, b, b, a)],
        )
        changed = self.output.replace(b"cp 23", b"cp 24")
        run.side_effect = [report, CompletedProcess([], 0, stdout=changed)]
        with self.assertRaisesRegex(ValueError, "output changed"):
            speed.compare(a, b, None, b"")
