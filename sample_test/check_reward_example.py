#!/usr/bin/env python
"""LLM 없이 reward 계산만 확인: 8개 질병 예시 트리에서 원본 코드 값과 논문 식 값을 나란히 출력.

    python check_reward_example.py
기대값 (L=3, λ=0.4, accumulation on, avg):  Q1 원본 1.8401 / 논문 1.6803,  Q2 원본 0.9855 / 논문 0.9234
"""
import contextlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import uot_bridge as B          # noqa: E402
import paper_reward as PR       # noqa: E402

D = ["Enteritis", "Gastritis", "Gastroenteritis", "Esophagitis",
     "Cholecystitis", "Appendicitis", "Pancreatitis", "Gastric ulcer"]


def Q(parent, q, yes, no):
    with contextlib.redirect_stdout(io.StringIO()):
        y, n = B.U.UoTNode(q, True, yes, parent), B.U.UoTNode(q, False, no, parent)
    parent.children.append((y, n))
    return y, n


with contextlib.redirect_stdout(io.StringIO()):
    S = B.U.UoTNode("ROOT", True, D)
S.set_config(3, False, "avg")        # UoTNode.set_config(n_extend_layers, none_acc, exp)
q1y, q1n = Q(S, "Q1 (4/4)", D[:4], D[4:])
Q(q1y, "Q1a (2/2)", D[:2], D[2:4]); Q(q1y, "Q1b (1/3)", D[:1], D[1:4])
Q(q1n, "Q1c (2/2)", D[4:6], D[6:]); Q(q1n, "Q1d (1/3)", D[4:5], D[5:])
q2y, q2n = Q(S, "Q2 (2/6)", D[:2], D[2:])
Q(q2n, "Q2a (3/3)", D[2:5], D[5:]); Q(q2n, "Q2b (2/4)", D[2:4], D[4:])

print(f"{'question':<10} {'R_u':>7} {'orig(yes)':>10} {'orig(no)':>9} {'paper':>7}")
for y, n in S.children:
    p = PR.split_prob(y, n)
    print(f"{y.question:<10} {PR.uncertainty_reward(p):>7.4f} {y.reward:>10.4f} {n.reward:>9.4f} "
          f"{PR.expected_reward(y, n, depth=2):>7.4f}")
