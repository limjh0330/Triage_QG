"""논문(NeurIPS 2024 UoT) 식 그대로의 reward 계산.  ``--reward_impl paper``

원본 ``src/uot/uot.py`` 의 UoTNode 트리를 그대로 읽어서 계산만 다르게 한다.
코드에서 질문 q (논문의 Answerer Node) 는 ``parent.children`` 안의 (yes_node, no_node) 쌍이고,
yes/no 노드 각각이 답을 받은 뒤의 Questioner Node 이다.

  식(9)  IG_v      = -pA log pA - pN log pN,   pA = |Ω_A| / (|Ω_A| + |Ω_N|)
  식(10) R_u(v)    = IG_v / (1 + |pA - pN| / λ)
         R_a(v)    = R_u(v) + R_a(Parent(v))                     (root 에서 leaf 로 누적)
         R_e(v)    = R_a(v)                         v 가 leaf
                   = pA R_e(v_A) + pN R_e(v_N)      v 가 Answerer Node
                   = (1/m) Σ R_e(w)                 v 가 Questioner Node
  식(11) q* = argmax R_e(q)

원본 코드와 다른 점: p 를 한 번만 곱함 / 내부 노드에서 R_u 를 다시 더하지 않음 /
|Ω_A|-|Ω_N| = 1 일 때 1.0 으로 고정하지 않음 / λ 인자가 실제로 적용됨.
"""
from __future__ import annotations

import math
from typing import List, Tuple


def uncertainty_reward(p: float, lam: float = 0.4) -> float:
    """식 (10). p = pA."""
    if p <= 0.0 or p >= 1.0:
        return 0.0
    ig = -p * math.log2(p) - (1 - p) * math.log2(1 - p)
    return ig / (1 + abs(2 * p - 1) / lam) if lam > 0 else ig


def split_prob(yes_node, no_node) -> float:
    a, b = len(yes_node.items), len(no_node.items)
    return a / (a + b) if (a + b) > 0 else 0.5


def simulated_pairs(node) -> List[Tuple]:
    """node 아래의 '시뮬레이션된 질문' 쌍만 (self-report / renew / 실제 응답으로 만든 쌍 제외)."""
    return [(y, n) for (y, n) in node.children
            if y.question not in ("self-report", "renew") and y.reply is None]


def expected_reward(yes_node, no_node, depth: int, lam: float = 0.4, accum: bool = True,
                    method: str = "avg", ra_parent: float = 0.0) -> float:
    """질문 (yes_node, no_node) 의 R_e. depth = 이 질문을 포함해 내다볼 질문 단계 수 (>=1)."""
    p = split_prob(yes_node, no_node)
    ra = uncertainty_reward(p, lam) + (ra_parent if accum else 0.0)       # R_a
    total = 0.0
    for v, pv in ((yes_node, p), (no_node, 1 - p)):
        pairs = simulated_pairs(v) if (depth > 1 and not v.is_terminal) else []
        if not pairs:                                                     # leaf
            re_v = ra
        else:                                                             # Questioner Node
            vals = [expected_reward(y, n, depth - 1, lam, accum, method, ra) for (y, n) in pairs]
            re_v = max(vals) if method == "max" else sum(vals) / len(vals)
        total += pv * re_v                                                # Answerer Node
    return total
