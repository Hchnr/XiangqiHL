"""Feedback-directed challengers. Keep a counterfactual without fitted terms."""

from copy import deepcopy
from learn.model import EVAL, OFFSET, O, PST, identity, initial


def seed():
    return dict(id=0, v=initial(), manual=initial())


def propose(parent, fit, number, seen, skip=0):
    """Interleave search experiments, grouped coordinate steps and refits.

    New directions are centred on the most recent provisional winner. Reject
    duplicate profiles before the games, including settings with disabled terms.
    """
    b, j = divmod(number - 1, 20)
    for retry in range(skip, skip + 40):
        c = deepcopy(parent)
        c["id"] = number
        v = c["v"]
        title = []

        def configure(**settings):
            for name, value in settings.items():
                for p in (v, c["manual"]):
                    p[O[name]] = value

        def add(label, start, step):
            title.append(label)
            for p in (v, c["manual"]):
                for i, d in enumerate(step, OFFSET + start):
                    p[i] += d

        def learn(name, factor, start, end, label):
            title.append(f"{label} {name}×{factor:g}")
            for k in range(start, end):
                i = OFFSET + k
                target = c["manual"][i] + round(factor * fit[name][k])
                v[i] = target

        def policy(scale):
            configure(policy=scale)
            v[-PST:] = fit["policy"]
            title.append(f"深搜安静着先验×{scale}")

        if retry:
            # Adjacent strength on a different piece class if the planned
            # perturbation is already in the lineage or has no behavioural effect.
            group = (j + b + retry) % 4
            name = ("mixed", "deep", "sharp", "outcome")[(j + retry) % 4]
            learn(
                name,
                (retry + 2) * 0.17,
                group * 50,
                group * 50 + 50,
                "分子位置表" + "车马炮兵"[group],
            )
        elif j == 0:
            if b == 0:
                configure(position=4)
                title.append("安静着按位置增量排序")
            else:
                policy([0, 2, 5, 1, 3][b])
        elif j == 1:
            configure(mobility=1)
            add(
                "车马炮活动与受困",
                362,
                [
                    [4, 8, 2, -12, -18, -10],
                    [2, 3, 1, -6, -5, -6],
                    [-3, 2, -2, 4, -6, 3],
                    [1, -3, 2, -5, 6, -5],
                    [3, 4, 1, -6, -10, 0],
                ][b],
            )
        elif j == 2:
            name = ("deep", "mixed", "sharp", "outcome", "deep")[b]
            learn(name, [1, 0.6, 0.75, 0.45, 1.5][b], 0, PST, "自弈全位置表")
        elif j == 3:
            configure(
                history=[32, 8, 64, 16, 100][b], killer=[1500, 900, 2000, 450, 1800][b]
            )
            title.append("历史与杀手着")
        elif j == 4:
            configure(pvs=1, late=[6, 4, 3, 8, 5][b], lmr=[0, 1, 1, 2, 2][b])
            title.append("主变搜索与晚着减深")
        elif j == 5:
            policy([1, 4, 3, 6, 2][b])
        elif j == 6:
            add(
                "将区距离与联兵",
                357,
                [
                    [5, 7, 4, 12, 18],
                    [4, 2, 2, 6, 10],
                    [-3, 4, 1, 5, -4],
                    [2, -3, -4, 8, 5],
                    [3, 5, 2, -4, 12],
                ][b],
            )
        elif j == 7:
            configure(qdepth=[6, 3, 8, 5, 7][b])
            title.append("静态搜索深度")
        elif j == 8:
            configure(check=[500, 1500, 200, 2000, 800][b])
            title.append("将军排序")
        elif j == 9:
            configure(tactical=1, mobility=1)
            learn(
                ["deep", "mixed", "outcome", "sharp", "deep"][b],
                [0.5, 1, 0.6, 0.4, 1.2][b],
                372,
                EVAL,
                "保护与攻击",
            )
        elif j == 10:
            add(
                "子力交换比",
                350,
                [
                    [70, 15, -15, 0, -10, -10],
                    [20, 30, -10, 10, 0, 0],
                    [-40, 20, 20, -10, 5, 5],
                    [20, -15, 25, 5, -15, -15],
                    [35, 15, 5, -5, 10, 10],
                ][b],
            )
        elif j == 11:
            configure(delta=[150, 80, 250, 50, 110][b])
            title.append("静态搜索收益界")
        elif j == 12:
            learn(
                ["mixed", "sharp", "outcome", "deep", "mixed"][b],
                [0.8, 1, 0.4, 1.2, 1.3][b],
                350,
                362,
                "子力与攻王拟合",
            )
        elif j == 13:
            configure(
                counter=[1800, 800, 2000, 400, 1400][b],
                recapture=[2000, 1000, 500, 1500, 0][b],
            )
            title.append("上手应对与回吃")
        elif j == 14:
            add(
                "双车、失车、守卫、残局兵",
                368,
                [
                    [25, 45, 18, 42],
                    [-15, 25, 12, 25],
                    [40, -30, 8, 12],
                    [10, 35, -12, 20],
                    [-10, 20, 14, -20],
                ][b],
            )
        elif j == 15:
            configure(mobility=1)
            learn(
                ["sharp", "deep", "mixed", "outcome", "deep"][b],
                [0.8, 1, 0.75, 0.5, 1.25][b],
                362,
                372,
                "活动性与残局拟合",
            )
        elif j == 16:
            configure(position=[8, 2, 12, 1, 6][b])
            title.append("位置排序与先验再平衡")
        elif j == 17:
            configure(lmr=[1, 2, 1, 2, 1][b], late=[5, 6, 9, 3, 4][b])
            title.append("晚着验证起点")
        elif j == 18:
            learn(
                ["outcome", "mixed", "deep", "sharp", "mixed"][b],
                [0.65, 1, 1.4, 1, 0.55][b],
                150,
                200,
                "过河兵位置拟合",
            )
        else:
            configure(mobility=1, tactical=1)
            learn(
                ["mixed", "deep", "sharp", "outcome", "mixed"][b],
                [0.5, 1, 0.8, 0.4, 1][b],
                0,
                EVAL,
                "全量联合拟合",
            )
        # Settings on inactive heuristics have no behavioural meaning.
        if v[O["lmr"]] == 0:
            configure(late=6)
        if identity(v) not in seen and v != parent["v"]:
            changed = sum(a != d for a, d in zip(v, parent["v"]))
            opts = {key: v[i] for key, i in O.items() if v[i] != parent["v"][i]}
            return c, dict(
                label="、".join(title), changed=changed, settings=opts, attempt=retry
            )
    raise RuntimeError("no new candidate")
