# Five observed PPO v1 rules

V1 is the guide’s fallback after v2 was reverted. V1 also failed the 5% opt-out limit. The five groups below cover all 36,000 logged customer-days in the twelve held-out windows. Percentages use the number of decisions in each group. Fatigue is measured before the day’s decision.

| Morning situation | What the café did | Frequency |
| --- | --- | ---: |
| Customer has already opted out | Sent nothing. The simulator blocks outreach in this situation. | 10,477 / 10,477 (100%) |
| Opted in on a weekend | Skipped outreach. | 7,102 / 7,102 (100%) |
| Opted in on a weekday, fatigue below 80 | Sent a menu message. Once starting fatigue reached 50, another message could trigger opt-out risk. **Counterintuitive at higher fatigue.** | 13,852 / 13,852 (100%) |
| Opted in on a weekday, fatigue 80–89 | Usually sent a menu message. The remaining 674 decisions were coupons. **Counterintuitive** because either action puts contact permission at risk. | 833 / 1,507 (55.3%) messages |
| Opted in on a weekday, fatigue 90–100 | Usually sent a coupon. The remaining 348 decisions were messages. **Counterintuitive** because the policy used more discounts as fatigue approached its maximum. | 2,714 / 3,062 (88.6%) coupons |

Selective weekly outreach had the highest profit among the evaluated policies that met the limit in every window. [PPO v1 log](logs/ppo_v1.csv) · [Version comparison](summary_v2.md)
