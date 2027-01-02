"""Rebuild the post-R595 development pools without the historical game archives."""

import argparse
import random
from hashlib import sha256
from multiprocessing import Pool
from pathlib import Path

from bench.archive import encoded
from bench.openings import keys, sample
from learn.run import save

START = 137532001
SIZES = dict(
    screen=6400,
    anchor=1600,
    smoke=64,
    pre=256,
    confirm=256,
    ablate=256,
    speed=128,
    ladder=64,
    target=256,
)
SHA = "11077462a59c7b0c34950430da848a05e344e29bad73cddaaf2fa318311e1fdf"

# These otherwise valid seeds were rejected by the canonical-prefix check
# against M1, HL100–600 and earlier draws. No old positions are needed to
# reproduce the resulting pool. The final digest covers all moves and splits.
EXCLUDED = {
    137532814,
    137533029,
    137533066,
    137533289,
    137533629,
    137533753,
    137534107,
    137534701,
    137536036,
    137536238,
    137536612,
    137537099,
    137537196,
    137537350,
    137537644,
    137538317,
    137538461,
    137538477,
    137538558,
    137538714,
    137539069,
    137539084,
    137539101,
    137539353,
    137539359,
    137540323,
    137540392,
    137540986,
    137541488,
    137541782,
    137542506,
    137543629,
    137543639,
    137543990,
    137545016,
}


# S68–83 have their own pilot, retest and clock splits. These draws also
# exclude every canonical prefix in the original 9,280-family development pool.
PROBE_START = 147532001
PROBE_SIZES = dict(screen=1024, anchor=256, retest=1024, pre=256, confirm=256)
PROBE_SHA = "604cb4ec11779bb17d90364228bf1c30106ad5119400e8d9b7b82579fcd4255f"
PROBE_EXCLUDED = {
    147532436,
    147533192,
    147533244,
    147533546,
    147533851,
    147534426,
    147534530,
    147534691,
    147534879,
    147535101,
    147535705,
}


# S84–87 additionally exclude both previous development pools.
FOLLOWUP_START = 157532001
FOLLOWUP_SIZES = dict(screen=256, anchor=64, retest=512, pre=256, confirm=256)
FOLLOWUP_SHA = "ea29bef707f9ba0d66a74ef3bf5de3f1a6466495c88150356c24d4e007e90271"
FOLLOWUP_EXCLUDED = {
    157532006,
    157532071,
    157532266,
    157532309,
    157532675,
    157532757,
    157533014,
    157533389,
    157533545,
}


# S88–111 exclude all earlier official and development openings.
FRONTIER_START = 167532001
FRONTIER_SIZES = dict(screen=1536, anchor=384, retest=1024, pre=256, confirm=256)
FRONTIER_SHA = "8ff5f8e9cdd334253172efe49f2f1255e9310c4bb7e59e2d3c31022d255e33c7"
FRONTIER_EXCLUDED = {
    167532534,
    167533583,
    167533617,
    167533877,
    167534435,
    167535539,
    167535663,
    167535817,
    167536091,
    167536161,
    167536342,
}

# S112–119 test short forcing sequences against S70.
FORCING_START = 177532001
FORCING_SIZES = dict(screen=512, anchor=128, retest=512, pre=256, confirm=256)
FORCING_SHA = "3aad4decb46e0c897fa0b275e91305d6eff53ef25400296f607890a8eb86977f"
FORCING_EXCLUDED = {
    177532046,
    177532050,
    177532556,
    177533027,
    177533037,
    177533225,
    177533249,
    177533490,
    177533920,
    177534271,
}

# Only clock games can distinguish the two time-management policies.
REPLY_START = 187532001
REPLY_SIZES = dict(smoke=64, pre=256, confirm=256)
REPLY_SHA = "d99644e9274264982136d16c4c8b58d0059d263bd69960e5ac56a03820b81ce1"
REPLY_EXCLUDED = {187532142, 187532586}

# S120 is a single fixed-node trial against S70.
HORIZON_START = 197532001
HORIZON_SIZES = dict(screen=64, anchor=16, retest=256, pre=256, confirm=256)
HORIZON_SHA = "518f4ade1882468ab0f299d737cc45a3f1ece784a94b593aa165ab3a131c30b2"
HORIZON_EXCLUDED = {197532235, 197532487, 197532512, 197533103, 197533150}

# S121–136 exclude all previous splits, including the FastReply clocks.
CONTEXT_START = 207532001
CONTEXT_SIZES = dict(screen=1024, anchor=256, retest=1024, pre=256, confirm=256)
CONTEXT_SHA = "a54ddb31a22944226ea7e75a321c266a9da7cb12acbb488d0b7b6aaac28d909c"
CONTEXT_EXCLUDED = {
    207532055,
    207532316,
    207532501,
    207533120,
    207534272,
    207534873,
    207535237,
    207535830,
}

# S137–144 reserve two independent 256-family retest blocks.
BALANCE_START = 217532001
BALANCE_SIZES = dict(screen=512, anchor=128, retest=512, pre=256, confirm=256)
BALANCE_SHA = "fc09955813a1fa9ce2789876049e2ce6c66a571b594f53cd4e995f673edd570d"
BALANCE_EXCLUDED = {
    217532432,
    217532484,
    217532510,
    217532694,
    217533346,
    217533482,
    217534331,
}

# Fixed S70 model, two binaries. Never reuse any model-selection games.
BUILD_START = 227532001
BUILD_SIZES = dict(smoke=64, pre=256, confirm=256)
BUILD_SHA = "7f09895d34a28e0b17cfd9fb90382df0f7e7fe89a05dc9b73eb0cbd3691bfdc2"
BUILD_EXCLUDED = {227532014, 227532059, 227532396, 227532452, 227532723}

# S145–156 use three independent 256-family retest blocks.
WINDOW_START = 237532001
WINDOW_SIZES = dict(screen=768, anchor=192, retest=768, pre=256, confirm=256)
WINDOW_SHA = "d598fe102c01af10c90bb61f5bc7b0316b6a49a4ef720f53bc304df98794ae9a"
WINDOW_EXCLUDED = {
    237532079,
    237532106,
    237532987,
    237533473,
    237533716,
    237533916,
    237534306,
    237534402,
    237534503,
    237534849,
    237535153,
}

# S157–164 are the first challengers against S156.
SCALE_START = 247532001
SCALE_SIZES = dict(screen=512, anchor=128, retest=512, pre=256, confirm=256)
SCALE_SHA = "c9b00c88fee1de67fd5826ad656dd4bfa063ed6fa6420058075a7cb68905d4bf"
SCALE_EXCLUDED = {
    247532152,
    247532231,
    247532449,
    247532588,
    247533243,
    247533523,
    247533997,
    247534273,
}

# S165–172 test one additional ply of checks and forks.
FORK_START = 257532001
FORK_SIZES = dict(screen=512, anchor=128, retest=512, pre=256, confirm=256)
FORK_SHA = "e87d9d329dfcaf8606587096ed595653e186798a333d372889edce1db1460d88"
FORK_EXCLUDED = {257532489, 257533663}

# S173–180 vary the scope and step size of the paired leaf evaluation.
PAIRED_START = 267532001
PAIRED_SIZES = dict(screen=512, anchor=128, retest=512, pre=256, confirm=256)
PAIRED_SHA = "93396d2b1dfa177319370b29f6733b0f5ba95a256ecdec19dbc408a30820329f"
PAIRED_EXCLUDED = {
    267532430,
    267532481,
    267532828,
    267532853,
    267533114,
    267533400,
    267533710,
    267534092,
    267534352,
}

# S181–188 test piece values conditional on both sides' attacking forces.
PHASE_START = 277532001
PHASE_SIZES = dict(screen=512, anchor=128, retest=512, pre=256, confirm=256)
PHASE_SHA = "4b2e5c5be48d638d20bdb3bb2c42fd58f978fe3fa55c6bda108fa2d029bd862f"
PHASE_EXCLUDED = {
    277532628,
    277532823,
    277533042,
    277533369,
    277533420,
    277533620,
    277533697,
    277534302,
}

# AdaptiveTime uses fresh clock openings after the S181–188 experiments.
ADAPTIVE_START = 287532001
ADAPTIVE_SIZES = dict(smoke=64, pre=256, confirm=256)
ADAPTIVE_SHA = "ec2a725bf4ac5a358e267e9102949576d5bd09c0888e7a3b9b756633d5720fd5"
ADAPTIVE_EXCLUDED = {287532029, 287532404, 287532522, 287532692}

# Combine the two independent evaluation fits on fresh opening families.
COMBINED_START = 297532001
COMBINED_SIZES = dict(screen=512, anchor=128, retest=512, pre=256, confirm=256)
COMBINED_SHA = "c6af96d678c56aba7ac61789a6d6fc7da9a70db35f4a45c0d07b250352d504e1"
COMBINED_EXCLUDED = {
    297532013,
    297532472,
    297532541,
    297532552,
    297532798,
    297533169,
    297533375,
    297533476,
    297533759,
    297533899,
    297533977,
}

# Cross internal scouts with protection from stacked depth reductions.
SCOUT_START = 307532001
SCOUT_SIZES = dict(screen=512, anchor=128, retest=512, pre=256, confirm=256)
SCOUT_SHA = "89cb955129c2918ab89a8470262dc0c3cf66c69debb224525ce197061ff1c027"
SCOUT_EXCLUDED = {
    307532156,
    307532179,
    307532417,
    307532565,
    307532635,
    307532648,
    307532806,
    307533094,
    307533642,
    307533888,
    307533916,
}

# Check late quiet escapes by threatened rooks, horses and cannons.
RETREAT_START = 317532001
RETREAT_SIZES = dict(screen=512, anchor=128, retest=512, pre=256, confirm=256)
RETREAT_SHA = "db62e208b20ebe26d03a1de2d0782ee540caa938ccb944a1c29238cdadbb77f3"
RETREAT_EXCLUDED = {
    317532084,
    317532099,
    317532104,
    317532697,
    317532761,
    317532831,
    317533003,
    317534052,
    317534173,
}

# Attack the exposed wing of an asymmetric palace.
WING_START = 327532001
WING_SIZES = dict(screen=512, anchor=128, retest=512, pre=256, confirm=256)
WING_SHA = "aa564c711542b394964b57a4c76ccd4b3a1f4cd383bf3b66d3387a20c25d25b1"
WING_EXCLUDED = {
    327532421,
    327532659,
    327532724,
    327532728,
    327532764,
    327532776,
    327532837,
    327532852,
    327533251,
    327533272,
    327533520,
    327533854,
    327533961,
    327534020,
    327534140,
}

# Evaluate threat corrections fitted to S156's own root choices.
RELABEL_START = 337532001
RELABEL_SIZES = dict(screen=512, anchor=128, retest=512, pre=256, confirm=256)
RELABEL_SHA = "53f3a170a251529949ba118055ae59757866992eb34310395aa1b4902a946bc6"
RELABEL_EXCLUDED = {
    337532407,
    337532462,
    337532577,
    337532623,
    337533418,
    337534244,
}

# The two S221–228 retest blocks were both used. Reserve a fresh
# post-selection comparison with R595 on a separate seed range.
DIRECT225_SHA = "176c5e05a4260b4b142b80e6bac353a80c020b029851cd46d8335558ba4c9937"

# S229–236 fit two phase samples per S225 training game.
RESIDUAL_START = 357532001
RESIDUAL_SIZES = dict(screen=512, anchor=128, retest=512, pre=256, confirm=256)
RESIDUAL_SHA = "bc2d4c039b1a15c4c00d581db3ca22d83899a3af04765bad28751bb5b6616c97"
RESIDUAL_EXCLUDED = {357532087, 357533168}

# S237–244 test the side-to-move adjustment, keeping S225's weights.
TEMPO_START = 367532001
TEMPO_SIZES = dict(screen=512, anchor=128, retest=512, pre=256, confirm=256)
TEMPO_SHA = "589cf5efa9dd97ea9bb8110b585078a780932afcb09e395c44ab9a845cff337e"
TEMPO_EXCLUDED = {367532245, 367532356, 367532723, 367532748, 367534028}

# Test whether S244's +16 bonus still benefits from larger values.
BONUS_START = 377532001
BONUS_SIZES = dict(screen=512, anchor=128, retest=512, pre=256, confirm=256)
BONUS_SHA = "a570c11768b872262b3307deb2ce75b05c35945754970a92205bf77540792939"
BONUS_EXCLUDED = {377532059, 377532799, 377533404, 377533420, 377533530, 377533867}

# S244 vs R595. Both blocks from the tempo retest pool were allocated.
DIRECT244_SHA = "05acfe6dbd5a7c6d1c5653a4391372e2f3fc803aa652a792bd748fd55136178d"

# S253–260 test tempo at longer capture horizons against S225.
QDEPTH_START = 397532001
QDEPTH_SIZES = dict(screen=512, anchor=128, retest=512, pre=256, confirm=256)
QDEPTH_SHA = "3a983266077fce71113d00554550171bc843b13fd92f7655b2afed8f6ad4897a"
QDEPTH_EXCLUDED = {
    397532805,
    397533219,
    397533230,
    397533290,
    397533379,
    397533433,
    397534028,
    397534100,
}

# Both qdepth retest blocks went to candidates. Keep the R595 check separate.
DIRECT259_SHA = "aa969d79dd8648549ae9ca89cedc7b38405d143b669b2e71dbf9a8e14969f9d2"

# S261–268 compare capture search and ordering against S259.
CAPTURES_START = 417532001
CAPTURES_SIZES = dict(screen=512, anchor=128, retest=512, pre=256, confirm=256)
CAPTURES_SHA = "408c0e6efa530890dae6d3930cd40665c9307185ef3337ebf76fda8f2b42f072"
CAPTURES_EXCLUDED = {
    417532137,
    417532245,
    417532619,
    417532777,
    417532787,
    417533694,
    417533735,
    417533772,
    417534155,
    417534230,
}

# S266 vs R595 uses a separate pool after both capture retests.
DIRECT266_SHA = "d0821a9d65f7f34a19aaa93d2bfbe6676beadb5651c4ed98ea81f5aea0b2ea54"

# S269 adds one continuation history adjustment to S259.
CONTINUATION_START = 437532001
CONTINUATION_SIZES = dict(screen=64, anchor=16, retest=256, pre=256, confirm=256)
CONTINUATION_SHA = "4311b6794827d15c1062e2cf0ba851d03d808e2bb89a4e97994d92064fe3ef6a"
CONTINUATION_EXCLUDED = {437532217, 437532690}

# S270 tests ProtectPV without changing PVS or the evaluation.
PROTECT_START = 447532001
PROTECT_SIZES = dict(screen=64, anchor=16, retest=256, pre=256, confirm=256)
PROTECT_SHA = "aaf63aef44aae665bb1027329f3c1feeddf53786c6e5b1afc38d758e97002e92"
PROTECT_EXCLUDED = {447532233, 447533018, 447533201}

# S271–278 isolate the root move index and minimum reduction depth.
ROOT_REDUCTION_START = 457532001
ROOT_REDUCTION_SIZES = dict(screen=512, anchor=128, retest=512, pre=256, confirm=256)
ROOT_REDUCTION_SHA = "ff2011343ec20e73f5d3246228440387aebf29046aea1aeaa1323a14934b843b"
ROOT_REDUCTION_EXCLUDED = {
    457532561,
    457532722,
    457532734,
    457532867,
    457533042,
    457533088,
    457533261,
    457533552,
    457533686,
    457533953,
    457533984,
}

# S279–286 test capture filters on top of S259.
QFILTER_START = 467532001
QFILTER_SIZES = dict(screen=512, anchor=128, retest=512, pre=256, confirm=256)
QFILTER_SHA = "3da50cf8ffab830ee91da76653125d8416955bd46272c92aa73bad72765a6f41"
QFILTER_EXCLUDED = {
    467532164,
    467532447,
    467532552,
    467532728,
    467532816,
    467533179,
    467533439,
    467533968,
    467533984,
    467534076,
}

# S287–294 adjust the prices of undefended pieces and rook threats.
EXPOSURE_START = 477532001
EXPOSURE_SIZES = dict(screen=512, anchor=128, retest=512, pre=256, confirm=256)
EXPOSURE_SHA = "62929ab477f1686c58acc08b2be1c96fbc423c52a90d667ec4b040846ac7797e"
EXPOSURE_EXCLUDED = {
    477532106,
    477532264,
    477533394,
    477533442,
    477533567,
    477533825,
    477533834,
    477534090,
    477534242,
}

# S295–300 isolate target switches after evasions.
QREPLY_START = 487532001
QREPLY_SIZES = dict(screen=384, anchor=96, retest=512, pre=256, confirm=256)
QREPLY_SHA = "aca8ae0063875f31da5d1daea4c8c81d1d36a0c6539a8bbe174e32e6242fd39b"
QREPLY_EXCLUDED = {
    487532331,
    487532342,
    487532592,
    487532695,
    487533307,
    487533384,
    487534061,
}

# S301–308 cross tempo with the quiescence horizon.
QTEMPO_START = 497532001
QTEMPO_SIZES = dict(screen=512, anchor=128, retest=512, pre=256, confirm=256)
QTEMPO_SHA = "920d8daf204170e97fbb9b6e9d766b6aff06da1e32a86f3ccc750df785621af4"
QTEMPO_EXCLUDED = {
    497532170,
    497532210,
    497532746,
    497532926,
    497532954,
    497533214,
    497533307,
    497533533,
}

# Two Release builds, both loading S259.
BUILD259_START = 507532001
BUILD259_SIZES = dict(smoke=64, pre=256, confirm=256)
BUILD259_SHA = "1735d25eb431b74b0918b3c235af164adf9b51621415088d9f996d46efdf7890"
BUILD259_EXCLUDED = {507532005, 507532206, 507532751}

# S309–310 reduce tempo in sparse positions.
ENDTEMPO_START = 517532001
ENDTEMPO_SIZES = dict(screen=128, anchor=32, retest=256, pre=256, confirm=256)
ENDTEMPO_SHA = "c1a4f34d6963242cda6980a733e690c407e7c2a17f5bb77208e91ac12d9d2d89"
ENDTEMPO_EXCLUDED = {
    517532111,
    517532277,
    517532541,
    517532617,
    517532918,
    517532979,
    517533188,
    517533246,
}

POOLS = {
    "context": (CONTEXT_START, CONTEXT_SIZES, CONTEXT_EXCLUDED, CONTEXT_SHA),
    "refinements": (START, SIZES, EXCLUDED, SHA),
    "probes": (PROBE_START, PROBE_SIZES, PROBE_EXCLUDED, PROBE_SHA),
    "followups": (FOLLOWUP_START, FOLLOWUP_SIZES, FOLLOWUP_EXCLUDED, FOLLOWUP_SHA),
    "forcing": (FORCING_START, FORCING_SIZES, FORCING_EXCLUDED, FORCING_SHA),
    "frontier": (FRONTIER_START, FRONTIER_SIZES, FRONTIER_EXCLUDED, FRONTIER_SHA),
    "reply": (REPLY_START, REPLY_SIZES, REPLY_EXCLUDED, REPLY_SHA),
    "horizon": (HORIZON_START, HORIZON_SIZES, HORIZON_EXCLUDED, HORIZON_SHA),
    "balance": (BALANCE_START, BALANCE_SIZES, BALANCE_EXCLUDED, BALANCE_SHA),
    "builds": (BUILD_START, BUILD_SIZES, BUILD_EXCLUDED, BUILD_SHA),
    "build259": (BUILD259_START, BUILD259_SIZES, BUILD259_EXCLUDED, BUILD259_SHA),
    "window": (WINDOW_START, WINDOW_SIZES, WINDOW_EXCLUDED, WINDOW_SHA),
    "scale": (SCALE_START, SCALE_SIZES, SCALE_EXCLUDED, SCALE_SHA),
    "forks": (FORK_START, FORK_SIZES, FORK_EXCLUDED, FORK_SHA),
    "paired": (PAIRED_START, PAIRED_SIZES, PAIRED_EXCLUDED, PAIRED_SHA),
    "phase": (PHASE_START, PHASE_SIZES, PHASE_EXCLUDED, PHASE_SHA),
    "adaptive": (ADAPTIVE_START, ADAPTIVE_SIZES, ADAPTIVE_EXCLUDED, ADAPTIVE_SHA),
    "combined": (COMBINED_START, COMBINED_SIZES, COMBINED_EXCLUDED, COMBINED_SHA),
    "scout": (SCOUT_START, SCOUT_SIZES, SCOUT_EXCLUDED, SCOUT_SHA),
    "retreat": (RETREAT_START, RETREAT_SIZES, RETREAT_EXCLUDED, RETREAT_SHA),
    "wing": (WING_START, WING_SIZES, WING_EXCLUDED, WING_SHA),
    "relabel": (RELABEL_START, RELABEL_SIZES, RELABEL_EXCLUDED, RELABEL_SHA),
    "residual": (RESIDUAL_START, RESIDUAL_SIZES, RESIDUAL_EXCLUDED, RESIDUAL_SHA),
    "tempo": (TEMPO_START, TEMPO_SIZES, TEMPO_EXCLUDED, TEMPO_SHA),
    "bonus": (BONUS_START, BONUS_SIZES, BONUS_EXCLUDED, BONUS_SHA),
    "qdepth": (QDEPTH_START, QDEPTH_SIZES, QDEPTH_EXCLUDED, QDEPTH_SHA),
    "captures": (CAPTURES_START, CAPTURES_SIZES, CAPTURES_EXCLUDED, CAPTURES_SHA),
    "continuation": (
        CONTINUATION_START,
        CONTINUATION_SIZES,
        CONTINUATION_EXCLUDED,
        CONTINUATION_SHA,
    ),
    "protect": (PROTECT_START, PROTECT_SIZES, PROTECT_EXCLUDED, PROTECT_SHA),
    "rootreduction": (
        ROOT_REDUCTION_START,
        ROOT_REDUCTION_SIZES,
        ROOT_REDUCTION_EXCLUDED,
        ROOT_REDUCTION_SHA,
    ),
    "qfilter": (QFILTER_START, QFILTER_SIZES, QFILTER_EXCLUDED, QFILTER_SHA),
    "exposure": (EXPOSURE_START, EXPOSURE_SIZES, EXPOSURE_EXCLUDED, EXPOSURE_SHA),
    "qreply": (QREPLY_START, QREPLY_SIZES, QREPLY_EXCLUDED, QREPLY_SHA),
    "qtempo": (QTEMPO_START, QTEMPO_SIZES, QTEMPO_EXCLUDED, QTEMPO_SHA),
    "endtempo": (ENDTEMPO_START, ENDTEMPO_SIZES, ENDTEMPO_EXCLUDED, ENDTEMPO_SHA),
    "direct225": (347532001, {"retest": 256}, {347532224, 347532278}, DIRECT225_SHA),
    "direct244": (387532001, {"retest": 256}, {387532161}, DIRECT244_SHA),
    "direct259": (407532001, {"retest": 256}, {407532330}, DIRECT259_SHA),
    "direct266": (427532001, {"retest": 256}, set(), DIRECT266_SHA),
}


def rebuild(pool, *, group=None, probes=False, followups=False, frontier=False):
    # Keep the original Python flags as aliases for archived commands.
    choices = {"probes": probes, "followups": followups, "frontier": frontier}
    enabled = [name for name, active in choices.items() if active]
    if group is not None:
        enabled.append(group)
    if len(enabled) > 1:
        raise ValueError("mixed opening pools")
    start, sizes, excluded, expected = POOLS[enabled[0] if enabled else "refinements"]
    todo = [name for name, n in sizes.items() for _ in range(n)]
    random.Random(start).shuffle(todo)
    groups = {name: [] for name in sizes}
    seen = set()
    seeds = range(start, start + 2 * len(todo))
    for seed, moves in enumerate(pool.imap(sample, seeds, chunksize=24), start):
        if not moves or seed in excluded:
            continue
        states = list(keys(moves))
        if not states or not seen.isdisjoint(states):
            raise ValueError(f"unexpected overlap at seed {seed}")
        seen.update(states)
        groups[todo.pop()].append(
            dict(
                seed=seed,
                moves=moves,
                origin="quiet-v1",
                split="dev",
                family_id=sha256(states[0].encode()).hexdigest()[:24],
            )
        )
        if not todo:
            break
    data = encoded(groups)
    if sha256(data).hexdigest() != expected:
        raise ValueError("unexpected opening pool digest")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    groups = parser.add_mutually_exclusive_group()
    for name in POOLS:
        if name != "refinements":
            groups.add_argument(
                f"--{name}", dest="group", action="store_const", const=name
            )
    args = parser.parse_args()
    with Pool(args.workers) as pool:
        save(args.output, rebuild(pool, group=args.group))
