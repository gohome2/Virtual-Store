"""Reward v2 keeps the profit points from v1 and charges for risky outreach.

V1 earned more profit than weekly outreach, but 70–81% opted out each window.
V2 deducts 0.10 points each time a message or coupon leaves fatigue at 60 or
higher, even when the customer stays. A full-price sale still earns one point.
"""

from typing import NamedTuple

from env import COUPON, MESSAGE, OPT_OUT_FATIGUE, OPT_OUT_PROBABILITY
from reward_v1 import reward_v1

# Assumption approved for v2: losing outreach permission costs one reward point.
OPT_OUT_LOSS_POINTS = 1.0
RISK_CONTACT_PENALTY = OPT_OUT_PROBABILITY * OPT_OUT_LOSS_POINTS


class RewardTerms(NamedTuple):
    profit: float
    risk_penalty: float

    @property
    def total(self) -> float:
        return self.profit + self.risk_penalty


def reward_terms(info) -> RewardTerms:
    risky_contact = info["action"] in (MESSAGE, COUPON) and info["fatigue"] >= OPT_OUT_FATIGUE
    return RewardTerms(reward_v1(info), -RISK_CONTACT_PENALTY if risky_contact else 0.0)


def reward_v2(info) -> float:
    return reward_terms(info).total
