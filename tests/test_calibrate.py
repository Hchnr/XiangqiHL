"""External node commands and paired differences on the same opening families."""

import gzip
import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from arena.referee import START, Referee
from bench.archive import digest, encoded
from tune import calibrate, timed


class Calibration(unittest.TestCase):
    def test_family_order_and_small_results(self):
        def stub(task, *, roles, mode, names):
            op, key, _, _ = task
            self.assertEqual(roles, [key.split("-")[0], "pika"])
            self.assertEqual(mode, calibrate.BUDGET)
            version = {"S70": 7, "S156": 11, "S225": 11}.get(roles[0])
            if version is not None:
                self.assertEqual(names[roles[0]], f"XiangqiHL HL v0.0.{version}")
            return (
                dict(
                    family=op["family_id"],
                    games=[
                        dict(result=r, moves=[r], trace=["large"])
                        for r in ("1-0", "0-1")
                    ],
                ),
                "digest",
            )

        with patch.object(calibrate, "work", side_effect=stub):
            for i, order in enumerate((timed.ROLES, timed.ROLES[::-1])):
                result = calibrate.family((i, dict(family_id="one"), None, None, None))
                self.assertEqual(list(result), order)
                for pair, sha in result.values():
                    self.assertEqual((pair["family"], sha), ("one", "digest"))
                    self.assertNotIn("trace", pair["games"][0])
            for role in ("S70", "S156", "S225"):
                row = calibrate.family(
                    (0, dict(family_id="one"), None, None, None), roles=[role]
                )
                self.assertEqual(list(row), [role])
        with self.assertRaisesRegex(ValueError, "distinct"):
            calibrate.run(None, None, None, [1, 1])
        with self.assertRaisesRegex(ValueError, "one calibration mode"):
            calibrate.run(None, None, None, [], window=(), relabel=())

    def test_challenge_bindings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "separate"):
                calibrate.challenge_inputs(root, root, None)
            new = root / "new"
            (new / "challenge").mkdir(parents=True)
            binary = new / "b0"
            binary.write_bytes(b"timed build")
            models = [Path(f"models/dev595/{name}.txt") for name in ("s70", "s46")]
            files = [digest(p) for p in [binary, *models]]
            info = dict(
                slot=70,
                clock=[10000, 100],
                roles=["S70", "S46"],
                files=files,
                pools=calibrate.PROBE_SHA,
                model=calibrate.S70,
                parent=calibrate.S46,
            )
            (new / "challenge/manifest.json").write_bytes(encoded(info))
            old = root / "calibration"
            old.mkdir()
            (root / "timed").mkdir()
            parent = digest(Path("models/hl600/selected.txt"))
            ref_files = ["previous", calibrate.BUILD_SHA, files[2], parent]
            ref = dict(
                model=calibrate.S46,
                parent=calibrate.PARENT,
                pools=calibrate.SHA,
                files=ref_files,
            )
            (root / "timed/manifest.json").write_bytes(encoded(ref))
            for name in ("manifest.json", "report.json"):
                (old / name).write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "changed reference"):
                calibrate.challenge_inputs(root, new, binary)
            manifest = dict(
                files=ref_files,
                roles=timed.ROLES,
                pools=calibrate.SHA,
                nodes=[32000, 300],
                pika=calibrate.HASHES,
                families=256,
            )
            (old / "manifest.json").write_bytes(encoded(manifest))
            trial = dict(files=["pair"] * 256)
            (old / "report.json").write_bytes(encoded(dict(Trial=trial, R595=trial)))
            paths, frozen, result = calibrate.challenge_inputs(root, new, binary)
            self.assertEqual(result, trial)
            self.assertEqual(frozen, [digest(p) for p in paths])
            binary.write_bytes(b"other build")
            with self.assertRaisesRegex(ValueError, "S70 challenge"):
                calibrate.challenge_inputs(root, new, binary)

            # S156 uses its own timed build. The earlier build only needs its
            # archived digest, even if it has since been replaced on disk.
            window = root / "window"
            with self.assertRaisesRegex(ValueError, "separate"):
                calibrate.window_inputs(root, new, new, binary)
            source = new / "calibration"
            source.mkdir()
            config = calibrate.calibration_manifest(frozen, calibrate.CHALLENGE)
            (source / "manifest.json").write_bytes(encoded(config))
            (source / "report.json").write_bytes(encoded(dict(S70=trial, Trial=trial)))
            clock = window / "challenge"
            clock.mkdir(parents=True)
            model = Path("models/dev595/s156.txt")
            (clock / "trial.txt").write_bytes(model.read_bytes())
            info.update(
                slot=156,
                model=calibrate.S156,
                parent=calibrate.S70,
                pools=calibrate.WINDOW_SHA,
                roles=["S156", "S70"],
                names={k: calibrate.ENGINE_NAMES[k] for k in calibrate.WINDOW},
                files=[digest(binary), digest(model), files[1]],
            )
            (clock / "manifest.json").write_bytes(encoded(info))
            paths, bound, _, _ = calibrate.window_inputs(root, new, window, binary)
            self.assertEqual(bound, [digest(p) for p in paths])
            binary.write_bytes(b"unexpected")
            with self.assertRaisesRegex(ValueError, "S156 challenge"):
                calibrate.window_inputs(root, new, window, binary)
            self.check_relabel_bindings(root, new, window, binary, bound, trial)
            config["files"][0] = "unbound"
            (source / "manifest.json").write_bytes(encoded(config))
            with self.assertRaisesRegex(ValueError, "changed S70"):
                calibrate.window_inputs(root, new, window, binary)

    def check_relabel_bindings(self, root, prior, window, binary, bound, trial):
        relabel = root / "relabel"
        clock = relabel / "challenge"
        clock.mkdir(parents=True)
        pool = relabel / "pools.json"
        pool.write_bytes(b"relabel openings")
        old = window / "calibration"
        old.mkdir()
        config = calibrate.calibration_manifest(bound, calibrate.WINDOW)
        (old / "manifest.json").write_bytes(encoded(config))
        report = dict(S156=trial, S70=trial)
        (old / "report.json").write_bytes(encoded(report))
        model = Path("models/dev595/s225.txt")
        candidate = clock / "trial.txt"
        candidate.write_bytes(model.read_bytes())
        # The S156 executable has already been replaced. Only S225 needs
        # its original timed executable for the new fixed-node games.
        binary.write_bytes(b"relabel build")
        binding = dict(
            slot=225,
            model=calibrate.S225,
            parent=calibrate.S156,
            roles=["S225", "S156"],
            names={"S225": "XiangqiHL HL v0.0.11", "S156": "XiangqiHL HL v0.0.11"},
            files=[digest(binary), digest(model), bound[1]],
            clock=[10000, 100],
            pools=digest(pool),
        )
        manifest = clock / "manifest.json"
        manifest.write_bytes(encoded(binding))

        def check():
            return calibrate.relabel_inputs(root, prior, window, relabel, binary)

        with patch.object(calibrate, "RELABEL_SHA", digest(pool)):
            with self.assertRaisesRegex(ValueError, "separate"):
                calibrate.relabel_inputs(root, prior, window, window, binary)
            paths, frozen, _, _, saved = check()
            self.assertEqual(saved, report)
            self.assertEqual(paths[:2], [binary, model.resolve()])
            self.assertEqual(frozen, [digest(p) for p in paths])
            for path, value, error in (
                (pool, b"other", "S225 opening pool"),
                (binary, b"other", "S225 challenge"),
                (candidate, b"other", "S225 challenge"),
                (manifest, encoded(dict(binding, names={})), "S225 challenge"),
                (manifest, encoded(dict(binding, pools="other")), "S225 challenge"),
                (old / "manifest.json", b"{}", "changed S156"),
                (old / "report.json", encoded(dict(report, S70={})), "unpaired S156"),
            ):
                original = path.read_bytes()
                path.write_bytes(value)
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, error):
                    check()
                path.write_bytes(original)

    def fixture(self, role):
        moves = ["b0c2", "b9c7", "c2b0", "c7b9"] * 2
        ref = Referee()
        for m in moves:
            ref.push(m)
        result, reason = ref.verdict()[:2]
        op = dict(family_id="one", seed=1, moves=moves[:1])
        roles = [role, "pika"]
        games = []
        for color, players in (("w", roles), ("b", roles[::-1])):
            trace = []
            for i in range(1, len(moves)):
                if players[i % 2] == "pika":
                    trace.append(dict(go="go nodes 300", nodes=360, depth=3))
                else:
                    trace.append(dict(go="go nodes 32000", nodes=32000, depth=6))
            games.append(
                dict(
                    color=color,
                    pair_id=f"{role}-000",
                    engine_ids=players,
                    family_id="one",
                    seed=1,
                    start_fen=START,
                    moves=moves,
                    prefix=1,
                    clock=[0, 0],
                    trace=trace,
                    final=ref.state.fen(),
                    result=result,
                    reason=reason,
                    exit=[0, 0],
                )
            )

        return op, roles, games

    def test_node_commands(self):
        op, roles, games = self.fixture("Trial")

        def verify():
            return timed.verify(
                op, "Trial-000", games, roles=roles, mode=calibrate.BUDGET
            )

        self.assertEqual(verify()["games"], games)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(calibrate, "work") as play,
        ):
            source = Path(tmp)
            path = source / "Trial-000.gz"
            path.write_bytes(gzip.compress(encoded(games)))
            task = (0, op, source, digest(path))
            self.assertEqual(calibrate.replay(task)[1], digest(path))
            with self.assertRaisesRegex(ValueError, "header"):
                calibrate.replay((0, {**op, "seed": 2}, source, digest(path)))
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed pair"):
                calibrate.replay(task)
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                calibrate.replay(task)
            self.assertFalse(path.exists())
            play.assert_not_called()
        games[1]["trace"][0]["nodes"] = 31999
        with self.assertRaisesRegex(ValueError, "node count"):
            verify()
        games[1]["trace"][0]["depth"] = 64
        verify()
        games[0]["trace"][0]["go"] = "go nodes 32000"
        with self.assertRaisesRegex(ValueError, "node command"):
            verify()

    @unittest.skipUnless(find_spec("numpy"), "bootstrap requires NumPy")
    def test_window_only_schedules_s156(self):
        self.check_schedule("window", "S156")

    @unittest.skipUnless(find_spec("numpy"), "bootstrap requires NumPy")
    def test_relabel_only_schedules_s225(self):
        self.check_schedule("relabel", "S225")

    def check_schedule(self, mode, active):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prior, current = root / "prior", root / "current"
            current.mkdir()
            records = {}
            sources = {"Trial": root, "R595": root, "S70": prior}
            comparisons = [timed.ROLES, calibrate.CHALLENGE]
            chain = [prior, current]
            if mode == "relabel":
                sources["S156"] = root / "window"
                comparisons.append(calibrate.WINDOW)
                chain.insert(1, sources["S156"])
            for role, directory in sources.items():
                op, _, games = self.fixture(role)
                file = directory / "calibration" / f"{role}-000.gz"
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(gzip.compress(encoded(games)))
                records[role] = [
                    calibrate.compact(
                        dict(family="one", games=games), digest(file), role
                    )
                ]
            reports = [calibrate.summarize([op], records, roles) for roles in comparisons]
            pools = root / "pools.json"
            pools.write_bytes(encoded(dict(target=[op])))
            files = [pools, pools]
            with (
                patch.dict(os.environ, PK=tmp),
                patch.dict(calibrate.SIZES, target=1),
                patch.object(calibrate, "HASHES", {}),
                patch.object(calibrate, "SHA", digest(pools)),
                patch.object(
                    calibrate,
                    f"{mode}_inputs",
                    return_value=(files, [digest(pools)] * 2, *reports),
                ),
                patch.object(calibrate, "Pool") as pool,
                patch.object(calibrate, "Queue"),
                patch("builtins.print"),
                patch.object(calibrate, "work") as play,
            ):
                workers = pool.return_value.__enter__.return_value
                workers.map.side_effect = workers.imap.side_effect = (
                    lambda f, jobs, chunksize: list(map(f, jobs))
                )

                def run():
                    calibrate.run(
                        root,
                        pools,
                        None,
                        [min(os.sched_getaffinity(0))],
                        **{mode: tuple(chain)},
                    )

                reports[-1]["difference"]["mean"] = 0.5
                with self.assertRaisesRegex(ValueError, "comparisons disagree"):
                    run()
                reports[-1]["difference"]["mean"] = 0
                saved = file.read_bytes()
                file.unlink()
                with self.assertRaises(FileNotFoundError):
                    run()
                self.assertFalse(file.exists())
                play.assert_not_called()
                file.write_bytes(saved)
                play.return_value = records[comparisons[-1][0]][0]
                run()
                self.assertEqual(play.call_args.kwargs["roles"], [active, "pika"])
                _, key, dest, commands = play.call_args.args[0]
                self.assertEqual(key, f"{active}-000")
                self.assertEqual(dest, current / "calibration")
                self.assertEqual(list(commands), [active])
                with self.assertRaises(FileNotFoundError):
                    run()  # A completed report cannot authorize a missing pair.
                play.assert_called_once()

    @unittest.skipUnless(find_spec("numpy"), "bootstrap requires NumPy")
    def test_difference_is_paired(self):
        ops = [dict(family_id=str(i), moves=["b0c2"]) for i in range(2)]

        def pair(family, credit):
            games = [
                dict(result=r, moves=[r])
                for r in ("1-0", "0-1")[:: 1 if credit else -1]
            ]
            return dict(family=family, games=games), "digest"

        records = {role: [pair("0", True), pair("1", False)] for role in timed.ROLES}
        report = calibrate.summarize(ops, records)
        self.assertEqual(report["difference"], dict(mean=0, low=0, high=0))
        records["S70"] = [pair("0", True), pair("1", True)]
        result = calibrate.summarize(ops, records, calibrate.CHALLENGE)
        self.assertEqual(list(result), ["S70", "Trial", "difference"])
        self.assertEqual(result["difference"]["mean"], 0.5)
        records["Trial"].reverse()
        with self.assertRaisesRegex(ValueError, "unpaired"):
            calibrate.summarize(ops, records)
