"""Finite structural interventions. No scalar sweep. Each proposal is used once."""

from hl.layout import METHODS, V4, EXTRA, W, PRIOR, SOURCE, SIZE, initial
from hl.fit import OBJECTIVES, POLICIES, subsets
from learn.model import O

SEARCH = [
    ("partial", "未完迭代采用已搜完的改进着"),
    ("qreject", "合法回吃链过滤亏损吃子"),
    ("reduce pvs", "浅层晚着减深后零窗验证"),
    ("futility", "静态差距裁剪安静着"),
    ("penalty", "失败安静着历史惩罚"),
    ("effort", "上一层子树工作量排序"),
    ("checkextend", "将军延伸"),
    ("seeorder", "亏损交换下沉"),
    ("reverse pvs", "反向无望剪枝"),
    ("dual", "保留第二杀手着"),
    ("qrecap", "静态深层只回吃或将军"),
    ("retake", "大子回吃延伸"),
    ("capturehistory", "吃子截断历史"),
    ("continuation", "相邻落点应对历史"),
    ("lmp pvs", "浅层后段安静着裁剪"),
    ("onereply", "唯一应着延伸"),
    ("escape", "受低值子攻击时脱离优先"),
    ("qlimit", "限制静态分支并豁免回吃"),
    ("centercheck", "将门附近将军排序"),
    ("drop", "一步可吃的大子落点筛除"),
    ("qfutility", "以站立分限制首个静态吃子"),
    ("fastroot", "根着沿用前五候选次序"),
    ("passed", "过河兵优先"),
    ("razor pvs", "低分窗口退回静态搜索"),
    ("qhint", "静态节点置换提示"),
    ("improve", "局势未改善时验证性减深"),
    ("kexchange", "优先原位交换"),
    ("quietsee", "安静候选落点安全复核"),
    ("qsafety", "静态续吃短链反驳"),
    ("rootcheck", "根节点将军排序"),
    ("iid pvs", "无置换提示的内部减深"),
    ("reduce protectpv pvs", "减深时保护高历史着"),
    ("partial fastroot effort", "根部候选与子树成本协同"),
    ("reduce protectpv lmp pvs", "高历史保护与晚着裁剪协同"),
    ("onereply checkextend retake", "强制应对延伸共享上限"),
    ("qreject qfutility qrecap", "静态交换链与回吃联合裁剪"),
    ("continuation dual penalty", "应对历史与失败惩罚协同"),
    ("reverse razor futility pvs", "双侧静态窗口筛选"),
    ("escape quietsee seeorder", "攻击来源和落点双向安全"),
    ("effort qhint capturehistory kexchange", "子树成本和吃子历史协同"),
]


def schedule():
    groups = list(subsets())
    # Each block covers eleven different families of evaluation terms,
    # rotated across estimators, and a new move comparison objective.
    order = [12, 0, 7, 8, 9, 5, 2, 15, 10, 11, 4, 1, 14, 13, 6, 3]
    recipes = []
    for block in range(5):
        names = [
            OBJECTIVES[block] + groups[order[(block * 3 + j) % 16]] for j in range(11)
        ]
        names.insert(4, POLICIES[block])
        for k in range(4):
            recipes.extend(
                ("search", key, title)
                for key, title in SEARCH[8 * block + 2 * k : 8 * block + 2 * k + 2]
            )
            recipes.extend(("fit", key, key) for key in names[3 * k : 3 * k + 3])
    used = {key for _, key, _ in recipes}
    recipes.extend(
        ("fit", name, name)
        for kind in OBJECTIVES
        for name in (kind + g for g in groups)
        if name not in used
    )
    return recipes


def apply(parent, spec, rows):
    kind, key, _ = spec
    v = parent.copy()
    if kind == "search":
        for method in key.split():
            if method == "pvs":
                v[O["pvs"]] = 1
            else:
                v[V4 + METHODS.index(method)] = 1
    else:
        fit = rows[key]
        if fit["rank"]:
            v[PRIOR:V4] = [0] * 350
            v[SOURCE:] = [0] * (SIZE - SOURCE)
            v[O["policy"]] = 1
            for i, d in fit["weights"]:
                v[i] = d
        else:
            # Residuals were trained on R096. Replace precisely the affected
            # groups; never repeatedly add a correction to the same feature.
            base = initial()
            for j in fit["scope"]:
                i = W + j if j < 377 else EXTRA + j - 377
                v[i] = base[i]
            for i, d in fit["weights"]:
                v[i] += d
    return v


def without_fit(v):
    b = initial()
    b[V4:EXTRA] = v[V4:EXTRA]
    b[O["pvs"]] = v[O["pvs"]]
    return b


def without_search(v):
    b = v.copy()
    b[V4:EXTRA] = [0] * (EXTRA - V4)
    b[O["pvs"]] = 0
    return b
