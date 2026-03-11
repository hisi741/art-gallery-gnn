"""
ガード配置ソルバー

Greedy: 最大被覆を繰り返し選択
IP: 整数計画法（PuLP + CBC）で最適解を求める
"""

import numpy as np
from pulp import (
    LpProblem, LpMinimize, LpVariable, LpBinary,
    lpSum, PULP_CBC_CMD, LpStatusOptimal,
)


def greedy_guard_placement(vis_sets: dict[int, set[int]]) -> list[int]:
    n = len(vis_sets)
    uncovered = set(range(n))
    guards = []
    while uncovered:
        best_v, best_count = -1, -1
        for v in range(n):
            cnt = len(vis_sets[v] & uncovered)
            if cnt > best_count:
                best_count = cnt
                best_v = v
        if best_v < 0 or best_count == 0:
            break
        guards.append(best_v)
        uncovered -= vis_sets[best_v]
    return guards


def ip_guard_placement(
    vis_sets: dict[int, set[int]],
    time_limit: float = 60.0,
    candidates: list[int] | None = None,
) -> list[int] | None:
    n = len(vis_sets)
    if candidates is None:
        candidates = list(range(n))
    targets = set(range(n))

    prob = LpProblem("art_gallery", LpMinimize)
    x = {v: LpVariable(f"x_{v}", cat=LpBinary) for v in candidates}
    prob += lpSum(x[v] for v in candidates)

    for t in targets:
        covering = [v for v in candidates if t in vis_sets[v]]
        if not covering:
            return None
        prob += lpSum(x[v] for v in covering) >= 1

    solver = PULP_CBC_CMD(msg=0, timeLimit=time_limit)
    prob.solve(solver)

    if prob.status == LpStatusOptimal:
        return [v for v in candidates if x[v].varValue and x[v].varValue > 0.5]
    return None


def ip_guard_placement_area(
    area_vis_sets: dict[int, set[int]],
    n_samples: int,
    time_limit: float = 60.0,
    candidates: list[int] | None = None,
) -> list[int] | None:
    """面積ベースIP: サンプル点をすべてカバーするガード集合を求める"""
    n_vertices = len(area_vis_sets)
    if candidates is None:
        candidates = list(range(n_vertices))

    prob = LpProblem("art_gallery_area", LpMinimize)
    x = {v: LpVariable(f"x_{v}", cat=LpBinary) for v in candidates}
    prob += lpSum(x[v] for v in candidates)

    for s in range(n_samples):
        covering = [v for v in candidates if s in area_vis_sets[v]]
        if not covering:
            continue
        prob += lpSum(x[v] for v in covering) >= 1

    solver = PULP_CBC_CMD(msg=0, timeLimit=time_limit)
    prob.solve(solver)

    if prob.status == LpStatusOptimal:
        return [v for v in candidates if x[v].varValue and x[v].varValue > 0.5]
    return None


def evaluate_guard_set(guards: list[int], vis_sets: dict[int, set[int]]) -> dict:
    n = len(vis_sets)
    covered = set()
    for g in guards:
        covered |= vis_sets[g]
    return {
        "n_guards": len(guards),
        "coverage": len(covered) / n if n > 0 else 0,
        "fully_covered": len(covered) == n,
    }
