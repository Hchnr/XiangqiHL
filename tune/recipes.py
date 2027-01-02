"""Frozen challengers. Slot numbers determine opponents and opening families."""

from itertools import product
from pathlib import Path

from hl.layout import DIRECTION, EXTRA, METHODS, PRIOR, SIZE, SOURCE, V4, W
from learn.model import O, identity

PARENT = "d32a5bdf726fb3a1c811e92e09b0f65bee5458113d0f0bda7e7bc6a3c6d28fa3"
S46 = "2f6007f3db03bfdd4bde0cb9a98d429ca29d9c2eb0803ffcd902d5c4f686fa80"
S70 = "1ec746a121d7c704d21fbaecfe4fe57506a2d24ec4f1199e7a70c4177abf17ae"
S156 = "6d0839d91c6ebde801214e9baca909954bf80fea314666e66ee0b1594927566c"
S225 = "d8cc3b9f9af8d0ec44ad234d83ee649048e0415eb31816dc318c88d7a1b8129b"
S244 = "689d52be3ed3a4b20bdd8d832386d4a51a4fba0820ec4725371675ce87247a5a"
S259 = "f92429b40dd525d176fa9d8822ba4478c41e90066d6539bd751c99245941bad9"
S266 = "7e2e88d7b0a2401af88441fce6e563d928f3ecbd46e2c9939a4700db58acf97f"
NEXT = 53
PROBES = range(68, 84)
FOLLOWUPS = range(84, 88)
FRONTIER = range(88, 112)
FORCING = range(112, 120)
HORIZON = range(120, 121)
CONTEXT = range(121, 137)
BALANCE = range(137, 145)
WINDOW = range(145, 157)
SCALE = range(157, 165)
FORKS = range(165, 173)
PAIRED = range(173, 181)
PHASE = range(181, 189)
COMBINED = range(189, 197)
SCOUT = range(197, 205)
RETREAT = range(205, 213)
WING = range(213, 221)
RELABEL = range(221, 229)
RESIDUAL = range(229, 237)
TEMPO = range(237, 245)
BONUS = range(245, 253)
QDEPTH = range(253, 261)
CAPTURES = range(261, 269)
CONTINUATION = range(269, 270)
PROTECT = range(270, 271)
ROOT_REDUCTION = range(271, 279)
QFILTER = range(279, 287)
EXPOSURE = range(287, 295)
QREPLY = range(295, 301)
QTEMPO = range(301, 309)
ENDTEMPO = range(309, 311)
S259_SLOTS = range(CAPTURES.start, ENDTEMPO.stop)
S225_SLOTS = frozenset((*RESIDUAL, *TEMPO, *QDEPTH))
S156_SLOTS = range(SCALE.start, RELABEL.stop)
S70_SLOTS = range(FOLLOWUPS.start, WINDOW.stop)
V11 = SIZE + 8 + 588 + 225 + 1
V15 = V11 + 75 + 175 + 2 + 16
V16 = V15 + 1
V17 = V16 + 1
V18 = V17 + 2
FITS = {
    "leaf": "00e7462aba6c5517d26b2ff137b3d02d0e9cd1821403331ae3693b7a97db36db",
    "order": "13b5094ca5d2713beeee0c1055690a00c43d641993dfc03c4b5a6bec48950f43",
    "contrast": "5a3a209aaf4b6d8d5e53be02fd9872f27153af611414d597006119ce7053ee43",
}


def read(path, expected, size=SIZE):
    v = list(map(int, Path(path).read_text().split()))
    if len(v) != size or identity(v) != expected:
        raise ValueError(f"unexpected model: {path}")
    return v


def parent_sha(slot):
    if slot in S259_SLOTS:
        return S259
    if slot in BONUS:
        return S244
    if slot in S225_SLOTS:
        return S225
    if slot in S156_SLOTS:
        return S156
    if slot in S70_SLOTS:
        return S70
    return PARENT if slot < NEXT else S46


def primary(slot, base):
    if slot in S259_SLOTS:
        return read("models/dev595/s259.txt", S259, V16)
    if slot in BONUS:
        return read("models/dev595/s244.txt", S244, V16)
    if slot in S225_SLOTS:
        return read("models/dev595/s225.txt", S225, V11)
    if slot in S156_SLOTS:
        return read("models/dev595/s156.txt", S156, V11)
    if slot < NEXT:
        return base
    if slot in S70_SLOTS:
        return read("models/dev595/s70.txt", S70, SIZE + 6)
    return read("models/dev595/s46.txt", S46, SIZE + 4)


# Sparse fits on the 6 material or 27 non-PST base features, in model order.
# Recompute with python -m tune.material. These are changes relative to R595.
CORRECTIONS = {
    "material": (126, 18, 18, -10, 1, 0),
    "terms": (
        82,
        11,
        20,
        -10,
        -2,
        -2,
        0,
        5,
        3,
        4,
        6,
        -24,
        1,
        1,
        -2,
        -11,
        22,
        -4,
        38,
        44,
        -1,
        -1,
        5,
        -38,
        -5,
        0,
        0,
    ),
}


def variants():
    base = read("models/hl600/selected.txt", PARENT)
    learned = {k: read(f"models/dev595/{k}.txt", sha) for k, sha in FITS.items()}
    out = []

    def variant(label, v):
        out.append((label, v))

    def change(v, **options):
        v = v.copy()
        for k, value in options.items():
            v[O[k] if k in O else V4 + METHODS.index(k)] = value
        return v

    # 00–11. Revisit numeric controls that binary switch schedules cannot reach.
    for options in (
        dict(pvs=1),
        dict(position=6),
        dict(counter=1400),
        dict(pvs=1, iid=0),
        dict(position=2),
        dict(pvs=1, protectpv=1),
        dict(position=12),
        dict(check=1700),
        dict(lmr=2, late=3),
        dict(qdepth=6),
        dict(history=130),
        dict(position=4, check=700),
    ):
        variant(
            " ".join(f"{k}={x}" for k, x in options.items()), change(base, **options)
        )

    # 12–20. Only mix the learned quiet-move terms. Keep the policy switch on.
    for k, v in learned.items():
        variant(k, v)
    for a, b in ((0.25, 0), (0.5, 0), (1.5, 0), (0.5, 0.5), (0.75, 0.25), (0, 0.4)):
        v = learned["order"].copy()
        for i in (*range(PRIOR, V4), *range(SOURCE, SIZE)):
            v[i] = round(a * learned["order"][i] + b * learned["contrast"][i])
        variant(f"{a} order + {b} contrast", v)

    # 21–28. One binary switch per independent trial.
    for k in (
        "qlimit",
        "qrecap",
        "retake",
        "penalty",
        "quietsee",
        "improve",
        "razor",
        "iid",
    ):
        setting = 1 - base[V4 + METHODS.index(k)]
        variant(f"{k}={setting}", change(base, **{k: setting}))

    # 29–38. RootLate, RootDepth, QuietTail, QCount in the v6 suffix.
    for suffix in (
        [5, 3, 0, 0],
        [8, 2, 0, 0],
        [0, 0, 10, 0],
        [0, 0, 0, 1],
        [3, 2, 0, 0],
        [0, 0, 5, 0],
        [5, 3, 10, 0],
        [0, 0, 16, 0],
        [12, 3, 0, 0],
        [5, 2, 8, 1],
    ):
        variant(f"v6 {suffix}", base + suffix)

    # 39–48. Test ordering before making quiet reductions more selective.
    for ix, suffix in (
        (13, [0, 0, 10, 0]),
        (14, [0, 0, 10, 0]),
        (16, [0, 0, 10, 1]),
        (13, [5, 3, 0, 0]),
        (14, [5, 3, 0, 0]),
        (13, [0, 0, 0, 1]),
        (14, [0, 0, 0, 1]),
        (13, [5, 3, 10, 1]),
        (14, [5, 3, 10, 1]),
        (16, [8, 3, 12, 1]),
    ):
        label, v = out[ix]
        variant(f"{label} v6 {suffix}", v + suffix)
    # 49–52. Test the unscaled fit, then shrink integer deltas by half.
    for scale in (1, 0.5):
        for label, changes in CORRECTIONS.items():
            v = base.copy()
            for i, delta in enumerate(changes, W + 350):
                v[i] += round(scale * delta)
            variant(f"{scale} {label}", v)

    # 53–64. The main opponent is now S46. Keep R595 on the anchor set.
    assert len(out) == NEXT
    parent = primary(NEXT, base)
    if parent != out[46][1]:
        raise ValueError("S46 no longer matches the validation winner")
    for suffix, opts in (
        ([5, 3, 16, 1], {}),
        ([5, 3, 16, 1], dict(drop=1)),
        ([5, 3, 10, 1], dict(drop=1)),
        ([5, 3, 16, 1], dict(lmp=0)),
        ([5, 3, 7, 1], {}),
        ([3, 3, 10, 1], {}),
        ([5, 2, 10, 1], {}),
        ([8, 3, 12, 1], {}),
        ([5, 3, 10, 1], dict(history=76)),
        ([5, 3, 10, 1], dict(killer=900)),
    ):
        settings = " ".join(f"{key}={value}" for key, value in opts.items())
        variant(
            f"S46 {suffix} {settings}".strip(), change(parent[:SIZE], **opts) + suffix
        )
    for i in (49, 51):
        label, fitted = out[i]
        v = parent.copy()
        v[W + 350 : PRIOR] = fitted[W + 350 : PRIOR]
        variant(f"S46 + {label}", v)

    # 65–67. Separate destination scores from the rest of the learned ordering.
    dest = parent.copy()
    dest[PRIOR:V4] = [round(0.75 * w) for w in dest[PRIOR:V4]]
    variant("S46 destination x 0.75", dest)
    variant("S46 penalty=0", change(parent, penalty=0))
    variant("S46 counter=600", change(parent, counter=600))
    return base, out


def probe_variants():
    """S68–83 use a separate pool, always against the frozen S46."""
    base, original = variants()
    parent = original[46][1]
    out = []
    for mate, penalty in ((1, 0), (2, 0), (3, 0), (4, 0), (0, 1), (4, 1)):
        out.append(
            (f"S46 mate={mate} searched_penalty={penalty}", parent + [mate, penalty])
        )

    # Isolate the cost and accuracy of the ordering and tactical switches.
    for method in ("escape", "quietsee", "rootcheck", "qrecap"):
        v = parent.copy()
        i = V4 + METHODS.index(method)
        v[i] = 1 - v[i]
        out.append((f"S46 {method}={v[i]}", v))
    for suffix in ([5, 3, 12, 1], [2, 2, 10, 1]):
        out.append((f"S46 {suffix}", parent[:SIZE] + suffix))

    # S17 and S19 are mixtures of the same training-only quiet priors.
    for i in (17, 19):
        name, fitted = original[i]
        out.append((f"S46 {name}", fitted + parent[SIZE:]))
    for name, a, b, scale in (
        ("source", SOURCE, DIRECTION, 0.5),
        ("destination", PRIOR, V4, 1.25),
    ):
        v = parent.copy()
        v[a:b] = [round(scale * x) for x in v[a:b]]
        out.append((f"S46 {name} x {scale}", v))
    return base, dict(zip(PROBES, out, strict=True))


def followup_variants():
    """S84–87 replace S70's two v7 options, preserving the S46 prefix."""
    base = read("models/hl600/selected.txt", PARENT)
    s46 = primary(PROBES.start, base)
    if primary(FOLLOWUPS.start, base) != s46 + [3, 0]:
        raise ValueError("unexpected S70 parent")
    # After the only evasion, after any evasion, at d=-1, and stalemate
    # detection with at most five pieces on the board, respectively.
    return base, {
        slot: (f"S46 mate={mate} searched_penalty=0", s46 + [mate, 0])
        for slot, mate in zip(FOLLOWUPS, (5, 6, 7, 8), strict=True)
    }


RELATIONS = {
    "partners": "b43a939592ed7bb33aa16cb3a94fb44db31f25aff79036862954551345ad9521",
    "pressure": "385dacf4bac03d495c879c210215a6f0b6154b75a50c1c45c969f50f5c696395",
    "combined": "c5f42f587e2d0ce873e35229e97bb7dd442e2e888094907e5ddf8c8d59369ebf",
    "palace": "3ac827cf314bf39dc53e09e5a1941641a0676d59ee097b9089992e689cd5a387",
    "tactical": "7550bdced421bc8f16e87309752068e339007bbec5dda7ff585c42c61786bb27",
}


def frontier_variants():
    """S88–111 compare selective search and self-play fits against S70."""
    base = read("models/hl600/selected.txt", PARENT)
    parent = primary(FRONTIER.start, base)
    out = []
    # S88–95. Separate capture probes and quiet counting before combining.
    for capture in (1, 2, 3):
        out.append((f"S70 capture_reduction={capture}", parent + [capture, 0]))
    for tail, capture in ((4, 0), (6, 0), (8, 0), (10, 0), (6, 2)):
        v = parent.copy()
        v[SIZE + 2] = tail
        name = f"S70 quiet_count=1 tail={tail} capture_reduction={capture}"
        out.append((name, v + [capture, 1]))

    # S96–102. Keep all ordering terms and search switches fixed.
    fitted = {}
    for name, sha in RELATIONS.items():
        v = read(f"models/dev595/{name}.txt", sha, SIZE + 6)
        fitted[name] = v
        out.append((f"S70 {name}", v))
    for name in ("partners", "combined"):
        pairs = zip(parent, fitted[name], strict=True)
        out.append((f"S70 half {name}", [a + round((b - a) / 2) for a, b in pairs]))

    # S103–111. Revisit ordering, reductions and checks with horizon mates on.
    out.append(("S70 original ordering", base + parent[SIZE:]))
    v = parent.copy()
    for i in (*range(PRIOR, V4), *range(SOURCE, SIZE)):
        v[i] = round(v[i] / 2)
    out.append(("S70 order x 0.5", v))
    for suffix in ([2, 2, 10, 1], [3, 3, 7, 1]):
        out.append((f"S70 {suffix}", parent[:SIZE] + suffix + parent[-2:]))
    for key, value in (
        ("qdepth", 6),
        ("checkextend", 1),
        ("retake", 1),
        ("rootcheck", 1),
        ("check", 900),
    ):
        v = parent.copy()
        v[O[key] if key in O else V4 + METHODS.index(key)] = value
        out.append((f"S70 {key}={value}", v))
    return base, dict(zip(FRONTIER, out, strict=True))


def forcing_variants():
    """S112–119 cross two probe scopes with four fixed ordering/evaluation profiles."""
    base, previous = frontier_variants()
    parent = primary(FORCING.start, base)
    pvs = parent.copy()
    pvs[O["pvs"]] = 1
    out = []
    for label, source in (
        ("S70", parent),
        ("S99", previous[99][1]),
        ("S111", previous[111][1]),
        ("S70 pvs=1", pvs),
    ):
        for mode in (9, 10):
            v = source.copy()
            v[SIZE + 4] = mode
            out.append((f"{label} mate={mode}", v))
    return base, dict(zip(FORCING, out, strict=True))


def horizon_variants():
    """S120 changes only the last quiet ply of S70."""
    base = read("models/hl600/selected.txt", PARENT)
    v = primary(HORIZON.start, base)
    v[SIZE + 4] = 11
    return base, {HORIZON.start: ("S70 mate=11", v)}


QUIET_FITS = {
    "hard": "65259371e27c3f3706ebd4cb38debd422422c87b3dacd4315af2a1b0bd34a310",
    "soft": "5d8b049c3565edf27bda5f086a12f5aefa5662d19539b4af91abec67060c0a64",
}
ALIGNED = {
    "aligned": "ab1ee3484172b1303fc3644cb60a69750f585c10406454bbd107ff78949b7d41",
    "aligned_play": "ff8e59befe4f39d171f4e070606c85104ee92d28f82d21b664e49f5b54caf447",
    "aligned_end": "7a74b5078634ce0c2c2a7e9b4fe998ed1598ed224e25b73290f4ddf07e6ca9ef",
}


def context_variants():
    """S121–136 compare quiet priors, alignment and third-ply captures."""
    base = read("models/hl600/selected.txt", PARENT)
    parent = primary(CONTEXT.start, base)
    out = []
    for name, sha in QUIET_FITS.items():
        v = read(f"models/dev595/{name}.txt", sha, SIZE + 8 + 588)
        out.append((f"S70 quiet {name}", v))
    soft = out[1][1]
    for scale in (2, 0.5):
        v = soft.copy()
        for i in (*range(PRIOR, V4), *range(SOURCE, SIZE), *range(SIZE + 8, len(v))):
            v[i] = round(scale * v[i])
        out.append((f"S70 quiet soft x {scale}", v))

    # Separate the two extra computations and their overlap with SEE.
    safety = soft[:-392] + [0] * 392
    contacts = soft[: SIZE + 8] + [0] * 196 + soft[-392:]
    out.extend([("S70 soft safety", safety), ("S70 soft contacts", contacts)])
    for name, source in (("safety", safety), ("full", soft)):
        v = source.copy()
        v[V4 + METHODS.index("escape")] = 0
        out.append((f"S70 soft {name} no escape", v))
    v = out[-1][1].copy()
    v[V4 + METHODS.index("quietsee")] = 0
    out.append(("S70 soft full no escape or quietsee", v))
    out.append(("S70 original tables + soft context", parent + soft[SIZE + 6:]))
    v = soft.copy()
    v[SIZE + 2] = 6
    out.append(("S70 soft tail=6", v))

    for name, sha in ALIGNED.items():
        v = read(f"models/dev595/{name}.txt", sha, SIZE + 6)
        out.append((f"S70 {name}", v))
    for name, source in (("S70", parent), ("S70 soft", soft)):
        v = source.copy()
        v[SIZE + 3] = 2
        out.append((f"{name} qcount=2", v))
    return base, dict(zip(CONTEXT, out, strict=True))


def balance_variants():
    """S137–144 vary force corrections alone or with earlier S70 changes."""
    base, previous = context_variants()
    parent = primary(BALANCE.start, base)
    size = SIZE + 8 + 588
    v = read(
        "models/dev595/balance.txt",
        "1143ce6c131e68f120f4fba743e20945a1ce15f2094ce704607c6f2e549c9e7e",
        size + 225,
    )
    if v[:size] != parent + [0] * (size - len(parent)):
        raise ValueError("balance fit must only change material matchups")

    def add_table(source, scale):
        return source + [0] * (size - len(source)) + [
            round(scale * w) for w in v[size:]
        ]

    out = [
        (f"S70 balance x {scale}", add_table(parent, scale))
        for scale in (1, 0.5, 0.25, 0.75)
    ]
    for slot in (133, 134, 135, 136):
        model = add_table(previous[slot][1], 0.5)
        out.append((f"S{slot} balance x 0.5", model))
    return base, dict(zip(BALANCE, out, strict=True))


def window_variants():
    """Cross root probes and fork checks on four fixed S70 profiles."""
    base, context = context_variants()
    _, balance = balance_variants()
    profiles = (
        ("S70", primary(WINDOW.start, base)),
        ("S135", context[135][1]),
        ("S134", context[134][1]),
        ("S142", balance[142][1]),
    )
    out = []
    for label, source in profiles:
        for root, fork in ((True, False), (False, True), (True, True)):
            v = source.copy()
            changes = [label]
            if root:
                v += [0] * (SIZE + 8 + 588 + 225 - len(v)) + [1]
                changes.append("root_pvs=1")
            if fork:
                v[SIZE + 4] = 12
                changes.append("mate_probe=12")
            out.append((" ".join(changes), v))
    return base, dict(zip(WINDOW, out, strict=True))


def scale_variants():
    """S157–164 alter only the strength or scope of material scaling."""
    base = read("models/hl600/selected.txt", PARENT)
    parent = primary(SCALE.start, base)
    size = len(parent) + 75
    native = read(
        "models/dev595/scale.txt",
        "41bb7f6b7e6d244cbb173b0d292d7ab1fa347a51bd7508e3e5b5e98b30bd1efb",
        size,
    )
    transfer = read(
        "models/dev595/scale70.txt",
        "d5f73d245b33a4aa67577b67dc0799052b5964dc19ac674dc316f8652ec5b8a6",
        size,
    )
    if native[:-75] != parent:
        raise ValueError("unexpected scale parent")
    table = native[-75:]
    out = [
        (f"S156 scale x {k}", parent + [round(k * x) for x in table])
        for k in (1, 0.5, 0.25, 0.75)
    ]
    out.append(("S156 attenuate only", parent + [min(0, x) for x in table]))
    # Both sides have at most two force units (rook=2, horse/cannon=1).
    end = [x if i // 15 <= 2 and i // 3 % 5 <= 2 else 0 for i, x in enumerate(table)]
    out.append(("S156 scale sparse", parent + end))
    for k in (0.5, 1):
        v = parent + [round(k * x) for x in transfer[-75:]]
        out.append((f"S156 scale70 x {k}", v))
    return base, dict(zip(SCALE, out, strict=True))


def fork_variants():
    """S165–172 try the extra fork probe with two capture filters."""
    base, scaled = scale_variants()
    parent = primary(FORKS.start, base)
    deeper = parent.copy()
    deeper[O["qdepth"]] = 5
    narrow = parent.copy()
    narrow[SIZE + 2] = 8
    out = []
    for name, profile in (
        ("S156", parent),
        ("S156 qdepth=5", deeper),
        ("S156 tail=8", narrow),
        ("S157", scaled[157][1]),
    ):
        for count in (1, 2):
            v = profile.copy()
            v[SIZE + 3 : SIZE + 5] = [count, 13]
            out.append((f"{name} mate_probe=13 qcount={count}", v))
    return base, dict(zip(FORKS, out, strict=True))


PAIRED_FITS = {
    "pair_core": "b3cd13e353d3ca1c25789124bbbc3cab63f95c079c46237484e9854a1de078c5",
    "pair_end": "2ddc04f4f6ee3e2c2b32e439f99d26bdbdbfde669ad4e227b7c685fce2e44c4a",
    "pair_tactics": "83a3644132e7d0434cf102b5957cddc8b1b9e4df19399e1fb18f0301aeac5337",
}


def paired_variants():
    """S173–180 vary only the two linear evaluation tables of S156."""
    base = read("models/hl600/selected.txt", PARENT)
    parent = primary(PAIRED.start, base)
    out = []
    for name, sha in PAIRED_FITS.items():
        fitted = read(f"models/dev595/{name}.txt", sha, len(parent))
        for scale in ((1, 0.5) if name == "pair_tactics" else (1, 0.5, 0.25)):
            v = [a + round(scale * (b - a)) for a, b in zip(parent, fitted, strict=True)]
            out.append((f"S156 {name} x {scale}", v))
    return base, dict(zip(PAIRED, out, strict=True))


def phase_variants():
    """S181–188 keep S156 search and vary the two material adjustments."""
    base, scaled = scale_variants()
    parent = primary(PHASE.start, base)
    padded = parent + [0] * 75
    fitted = read(
        "models/dev595/phase.txt",
        "393fabd8d860efb9280314531dd4283a8a79813a1696b47a67cba0256bb16a42",
        len(padded) + 175,
    )
    if fitted[:-175] != padded:
        raise ValueError("unexpected phase parent")
    table = fitted[-175:]
    sparse = [
        x if max(divmod(i // 7, 5)) <= 2 else 0 for i, x in enumerate(table)
    ]
    out = []
    for name, prefix, values, steps in (
        ("phase", padded, table, (1, 0.5, 0.25, 0.75)),
        ("sparse", padded, sparse, (1, 0.5)),
        ("phase+scale50", scaled[158][1], table, (1, 0.5)),
    ):
        for step in steps:
            v = prefix + [round(step * x) for x in values]
            out.append((f"S156 {name} x {step}", v))
    return base, dict(zip(PHASE, out, strict=True))


def combined_variants():
    """S189–196 combine the paired linear fits with the S181 and S182 tables."""
    base, paired = paired_variants()
    _, phase = phase_variants()
    parent = primary(COMBINED.start, base)
    out = []
    for a in (174, 175, 178, 180):
        v = paired[a][1]
        if (
            v[:W] != parent[:W]
            or v[W + 350 : W + 356] != parent[W + 350 : W + 356]
            or v[PRIOR:EXTRA] != parent[PRIOR:EXTRA]
            or v[SOURCE:] != parent[SOURCE:]
        ):
            raise ValueError(f"unexpected paired parent for S{a}")
        for b in (181, 182):
            material = phase[b][1]
            if material[:-175] != parent + [0] * 75:
                raise ValueError(f"unexpected phase parent or scale for S{b}")
            out.append((f"S{a} + S{b}", v + material[len(parent) :]))
    return base, dict(zip(COMBINED, out, strict=True))


def scout_variants():
    """S197–204 vary scout depth and protection after reduced searches."""
    base = read("models/hl600/selected.txt", PARENT)
    padded = primary(SCOUT.start, base) + [0] * (75 + 175)
    out = []
    for scout in range(4):
        # Guard 1 protects direct children of root reductions. Guard 2
        # extends the same protection to reductions at internal nodes.
        for guard in ((1, 2) if scout == 0 else (0, 2)):
            label = f"S156 scout={scout} guard={guard}"
            out.append((label, padded + [scout, guard]))
    return base, dict(zip(SCOUT, out, strict=True))


def retreat_variants():
    """S205–212 vary QuietCount on four frozen profiles, preserving each format."""
    base, forks = fork_variants()
    _, paired = paired_variants()
    _, phase = phase_variants()
    out = []
    for slot, source in (
        (156, primary(RETREAT.start, base)),
        (165, forks[165][1]),
        (174, paired[174][1]),
        (182, phase[182][1]),
    ):
        if source[SIZE + 7] != 0:
            raise ValueError(f"expected QuietCount=0 for S{slot}")
        for escape in (2, 3):
            v = source.copy()
            v[SIZE + 7] = escape
            out.append((f"S{slot} escape={escape}", v))
    return base, dict(zip(RETREAT, out, strict=True))


def wing_variants():
    """S213–220 vary the advisor and elephant terms on three frozen profiles."""
    base, paired = paired_variants()
    _, phase = phase_variants()
    v14 = SIZE + 8 + 588 + 225 + 1 + 75 + 175 + 2
    padded = primary(WING.start, base) + [0] * 252
    fitted = read(
        "models/dev595/wing.txt",
        "2ebb65cbbfe9cefcc4023646b6c85dff24d49155c76122c159b03eb7f8502e68",
        v14 + 16,
    )
    if fitted[:-16] != padded:
        raise ValueError("unexpected wing parent")
    table = fitted[-16:]
    out = []
    for slot, prefix, name, values, steps in (
        (156, padded, "wing", table, (1, 0.5, 1.5, 2)),
        (156, padded, "advisor", table[:8] + [0] * 8, (1, 1.5)),
        (174, paired[174][1] + [0] * 252, "wing", table, (1,)),
        (182, phase[182][1] + [0] * 2, "wing", table, (1,)),
    ):
        if len(prefix) != v14:
            raise ValueError(f"unexpected wing source length for S{slot}")
        for step in steps:
            v = prefix + [round(step * x) for x in values]
            out.append((f"S{slot} {name} x {step}", v))
    return base, dict(zip(WING, out, strict=True))


RELABEL_FITS = {
    "root_huber": "5ed9bf4a56f32beb662b8fa66205041e2344f39363266a72f61ebbef7e7f02f2",
    "root_clip": "d8cc3b9f9af8d0ec44ad234d83ee649048e0415eb31816dc318c88d7a1b8129b",
}
# Model offsets for tune.relations.THREATS. Screening works without NumPy.
RELABEL_WEIGHTS = {
    *range(W + 372, W + 376),
    *range(EXTRA + 399, EXTRA + 497),
    *range(EXTRA + 546, EXTRA + 588),
}


def _steps(parent, fitted, factors):
    delta = [b - a for a, b in zip(parent, fitted, strict=True)]
    for factor in factors:
        yield factor, [a + round(factor * d) for a, d in zip(parent, delta, strict=True)]


def relabel_variants():
    """S221–228 scale two threat evaluations fitted to S156 search differences."""
    base = read("models/hl600/selected.txt", PARENT)
    parent = primary(RELABEL.start, base)
    out = []
    for name, sha in RELABEL_FITS.items():
        fitted = read(f"models/dev595/{name}.txt", sha, len(parent))
        if any(a != fitted[i] and i not in RELABEL_WEIGHTS for i, a in enumerate(parent)):
            raise ValueError(f"unexpected coefficient outside THREATS in {name}")
        for factor, v in _steps(parent, fitted, (1, 0.5, 0.25, 1.5)):
            out.append((f"S156 {name} x {factor}", v))
    return base, dict(zip(RELABEL, out, strict=True))


# S225 residual corrections. Retain each fit at its original step and half
# strength, plus a larger step for both of the contact-based fits.
RESIDUAL_FITS = {
    "res_contact": "40f96e1fd40180ccd57e22d5273f0f1eeabd622e110877baeefac7d00f8d689e",
    "res_tactical": "128a295d4bdc2ba748011a7f4f351ea9d0a9687daf557989951938f845e13520",
    "res_square": "bf8c8e8bfeff9daff020c9996f5e8fd13cf4499318ea96a2267ecea735ba2f08",
}


def residual_variants():
    """S229–236 apply three independent fits to S225 at fixed step sizes."""
    base = read("models/hl600/selected.txt", PARENT)
    parent = primary(RESIDUAL.start, base)
    trials = []
    for name, sha in RESIDUAL_FITS.items():
        fitted = read(f"models/dev595/{name}.txt", sha, V11)
        factors = (1, 0.5) if name == "res_square" else (1, 0.5, 1.5)
        for factor, v in _steps(parent, fitted, factors):
            trials.append((f"S225 {name} x {factor}", v))
    return base, dict(zip(RESIDUAL, trials, strict=True))


def tempo_variants():
    """S237–244 keep S225 intact and add a search-only tempo term."""
    base = read("models/hl600/selected.txt", PARENT)
    parent = primary(TEMPO.start, base)
    padded = parent + [0] * (V15 - len(parent))
    bonuses = (2, 4, 6, 7, 8, 10, 12, 16)
    return base, {
        slot: (f"S225 tempo={bonus}", padded + [bonus])
        for slot, bonus in zip(TEMPO, bonuses, strict=True)
    }


def bonus_variants():
    """S245–252 change only the final tempo entry in the S244 benchmark."""
    base = read("models/hl600/selected.txt", PARENT)
    parent = primary(BONUS.start, base)
    bonuses = (18, 20, 22, 24, 28, 32, 40, 48)
    return base, {
        slot: (f"S244 tempo={bonus}", parent[:-1] + [bonus])
        for slot, bonus in zip(BONUS, bonuses, strict=True)
    }


def qdepth_variants():
    """S253–260 cross tempo and capture filtering at two deeper horizons."""
    base = read("models/hl600/selected.txt", PARENT)
    parent = primary(QDEPTH.start, base)
    padded = parent + [0] * (V15 - len(parent))
    trials = []
    for bonus in (16, 24):
        for depth in (5, 6):
            for count in (1, 2):
                v = padded + [bonus]
                v[O["qdepth"]] = depth
                v[SIZE + 3] = count
                label = f"S225 tempo={bonus} qdepth={depth} qcount={count}"
                trials.append((label, v))
    return base, dict(zip(QDEPTH, trials, strict=True))


def capture_variants():
    """S261–268 test capture history, reductions and extended fork checks."""
    base = read("models/hl600/selected.txt", PARENT)
    parent = primary(CAPTURES.start, base)
    trials = []
    # The eighth corner of this grid is the unchanged S259. Instead, pair
    # the extra fork checks with the third-ply capture exception from S260.
    for probe in (12, 13):
        for reduction in (0, 1):
            for history in (0, 1):
                if (probe, reduction, history) == (12, 0, 0):
                    continue
                v = parent.copy()
                v[SIZE + 4] = probe
                v[SIZE + 6] = reduction
                v[V4 + METHODS.index("capturehistory")] = history
                label = f"S259 probe={probe} capture_reduction={reduction} capturehistory={history}"
                trials.append((label, v))
    extra = parent.copy()
    extra[SIZE + 4] = 13
    extra[SIZE + 3] = 2
    trials.append(("S259 probe=13 qcount=2", extra))
    return base, dict(zip(CAPTURES, trials, strict=True))


def continuation_variants():
    """S269 changes only the quiet reply penalty on top of S259."""
    base = read("models/hl600/selected.txt", PARENT)
    v = primary(CONTINUATION.start, base) + [8]
    return base, {CONTINUATION.start: ("S259 continuation_rate=8", v)}


def protect_variants():
    """S270 restores full depth to protected quiets in the internal search."""
    base = read("models/hl600/selected.txt", PARENT)
    v = primary(PROTECT.start, base)
    v[V4 + METHODS.index("protectpv")] = 1
    return base, {PROTECT.start: ("S259 protectpv=1", v)}


def root_reduction_variants():
    """S271–278 change when to reduce quiet moves at the root."""
    base = read("models/hl600/selected.txt", PARENT)
    parent = primary(ROOT_REDUCTION.start, base)
    trials = []
    for late in (1, 3, 7, 10):
        for depth in (2, 3):
            v = parent.copy()
            v[SIZE : SIZE + 2] = late, depth
            trials.append((f"S259 root_late={late} root_depth={depth}", v))
    return base, dict(zip(ROOT_REDUCTION, trials, strict=True))


def qfilter_variants():
    """S279–286 isolate exchange and material pruning in quiescence."""
    base = read("models/hl600/selected.txt", PARENT)
    parent = primary(QFILTER.start, base)
    # Skip the unchanged parent. The last trial also removes delta pruning
    # to isolate its effect when QFutility is off.
    grid = list(product((1, 0), (0, 1), (1, 0), (50,)))[1:]
    trials = []
    for reject, safety, futility, delta in [*grid, (1, 0, 0, 0)]:
        v = parent.copy()
        v[V4 + METHODS.index("qreject")] = reject
        v[V4 + METHODS.index("qsafety")] = safety
        v[V4 + METHODS.index("qfutility")] = futility
        v[O["delta"]] = delta
        label = f"S259 qreject={reject} qsafety={safety} qfutility={futility} delta={delta}"
        trials.append((label, v))
    return base, dict(zip(QFILTER, trials, strict=True))


def exposure_variants():
    """S287–294 price undefended targets and geometric rook attacks."""
    base = read("models/hl600/selected.txt", PARENT)
    parent = primary(EXPOSURE.start, base)
    trials = []
    for penalty, attack in ((12, 0), (24, 0), (0, 8), (0, 16), (12, 8)):
        groups = ("B", "BA", "BN", "BAN") if penalty and attack else ("B",)
        for targets in groups:
            v = parent.copy()
            for piece in targets:
                t = "RNCPABK".index(piece)
                v[EXTRA + 553 + t] -= penalty
                v[EXTRA + 448 + t] += attack
            label = f"S259 targets={targets} undefended={-penalty} rook={attack}"
            trials.append((label, v))
    return base, dict(zip(EXPOSURE, trials, strict=True))


def qreply_variants():
    """S295–300 cross the evasion filter with internal capture reductions."""
    base = read("models/hl600/selected.txt", PARENT)
    parent = primary(QREPLY.start, base)
    trials = []
    for probe, reduction in product((14, 15, 16), (0, 1)):
        v = parent.copy()
        v[SIZE + 4] = probe
        v[SIZE + 6] = reduction
        trials.append((f"S259 probe={probe} capture_reduction={reduction}", v))
    return base, dict(zip(QREPLY, trials, strict=True))


def qtempo_variants():
    """S301–308 test tempo at the S259 horizon and two plies beyond."""
    base = read("models/hl600/selected.txt", PARENT)
    parent = primary(QTEMPO.start, base)
    trials = []
    for tempo in (20, 24, 28, 32):
        # At +24, depth six is the parent. Use its slot to test depth seven.
        for depth in ((7, 8) if tempo == 24 else (6, 8)):
            v = parent.copy()
            v[O["qdepth"]] = depth
            v[V15] = tempo
            trials.append((f"S259 tempo={tempo} qdepth={depth}", v))
    return base, dict(zip(QTEMPO, trials, strict=True))


def endtempo_variants():
    """S309–310 use less tempo with at most six attacking pieces left."""
    base = read("models/hl600/selected.txt", PARENT)
    parent = primary(ENDTEMPO.start, base)
    return base, {
        slot: (f"S259 threshold=6 discount={discount}", parent + [0, 6, discount])
        for slot, discount in zip(ENDTEMPO, (8, 4), strict=True)
    }
