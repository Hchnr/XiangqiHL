"""Small synchronous UCI client. All searches send the complete prefix."""

import queue
import re
import subprocess
import threading
import time
from contextlib import suppress

from .referee import ONGOING, START, decode


class ProtocolError(RuntimeError):
    pass


def _pump(stream, lines):
    try:
        for line in stream:
            lines.put(line.rstrip())
    finally:
        lines.put(None)


def position_command(game):
    initial = game.history[0].fen()
    head = "startpos" if initial == START else "fen " + initial
    return "position " + head + (" moves " + " ".join(game.moves) if game.moves else "")


class UCI:
    def __init__(self, argv, timeout=15):
        self.timeout = timeout
        self.lines = queue.Queue()
        self.log = []
        self.name = ""
        self.options = {}
        self.proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self.reader = threading.Thread(
            target=_pump, args=(self.proc.stdout, self.lines), daemon=True
        )
        self.reader.start()
        try:
            self._send("uci")
            for line in self._until(lambda s: s == "uciok"):
                if line.startswith("id name "):
                    self.name = line[8:]
                match = re.match(r"option name (.*?) type (\w+)", line)
                if match:
                    self.options[match[1]] = match[2]
            if not self.name:
                raise ProtocolError("no engine identity")
            self.ready()
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        if self.proc.poll() is None:
            try:
                self._send("quit")
                self.proc.wait(timeout=1)
            except (ProtocolError, subprocess.TimeoutExpired):
                self.proc.kill()
        self.proc.wait()
        self.reader.join(timeout=1)
        # A child can close its input before waitpid sees its exit. A
        # failed final quit may still be buffered. Preserve the original EOF.
        with suppress(BrokenPipeError):
            self.proc.stdin.close()
        self.proc.stdout.close()

    def _send(self, cmd):
        if "\n" in cmd or "\r" in cmd:
            raise ValueError("multiline command")
        if self.proc.poll() is not None:
            raise ProtocolError("engine has exited")
        self.log.append("> " + cmd)
        try:
            self.proc.stdin.write(cmd + "\n")
            self.proc.stdin.flush()
        except OSError as exc:
            raise ProtocolError("broken UCI stream") from exc

    def _until(self, finished):
        deadline = time.monotonic() + self.timeout
        reply = []
        while True:
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise queue.Empty
                line = self.lines.get(timeout=remaining)
            except queue.Empty as exc:
                self.proc.kill()
                raise TimeoutError(f"UCI deadline reached: {self.log[-3:]}") from exc
            if line is None:
                raise ProtocolError(f"unexpected UCI EOF: {self.log[-3:]}")
            self.log.append("< " + line)
            if "CRITICAL ERROR" in line or line.startswith(
                ("Unknown command", "No such option")
            ):
                raise ProtocolError(line)
            reply.append(line)
            if finished(line):
                return reply

    def ready(self):
        self._send("isready")
        self._until(lambda s: s == "readyok")

    def configure(self, **options):
        for name in options:
            if name not in self.options:
                raise ValueError(f"unsupported option {name}")
        for name, value in options.items():
            if isinstance(value, bool):
                value = str(value).lower()
            self._send(f"setoption name {name} value {value}")
        self.ready()

    def new_game(self):
        self._send("ucinewgame")
        self.ready()

    def bestmove(self, game, nodes):
        if type(nodes) != int or nodes < 1:
            raise ValueError("expected positive nodes")
        choices = game.legal()
        if game.verdict(choices) != ONGOING:
            raise ValueError("search after game end")
        self._send(position_command(game))
        self._send(f"go nodes {nodes}")
        last = self._until(lambda s: s.startswith("bestmove"))[-1].split()
        if len(last) < 2 or last[0] != "bestmove" or last[1] not in choices:
            raise ProtocolError(f"illegal response {last!r} at {game.state.fen()}")
        return last[1]

    def perft(self, game, depth):
        """Pikafish extension. Return both total leaves and root branches."""
        if type(depth) != int or depth < 1:
            raise ValueError("expected positive depth")
        self._send(position_command(game))
        self._send(f"go perft {depth}")
        reply = self._until(lambda s: s.startswith("Nodes searched:"))
        counts = {}
        for line in reply:
            m = re.fullmatch(r"([a-i]\d[a-i]\d):\s*(\d+)", line)
            if m:
                decode(m[1])
                if m[1] in counts:
                    raise ProtocolError("duplicate perft branch")
                counts[m[1]] = int(m[2])
        total = int(reply[-1].split(":")[1])
        if sum(counts.values()) != total:
            raise ProtocolError("partial perft response")
        return total, counts
