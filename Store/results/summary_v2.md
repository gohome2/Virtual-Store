# PPO v2 evaluation

All policies used the same 12 held-out 30-day windows, customers and seeds. The opt-out limit is 5% in each window.
Profit here covers the outreach cohort only. The store-wide replay also includes assumed walk-in sales. Reward points and executed action counts are totals across all windows. Every policy is scored with the v2 formula for comparison. The profit term on the PPO v1 row also gives its original v1 reward total.

| Policy | Mean 30-day profit (KRW) | Mean opt-outs | Worst opt-outs | Meets limit | Mean daily visitors | Nothing | Messages | Coupons | Profit term (points) | Risk penalty (points) | V2 total (points) |
| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PPO v2 | 1,356,000 | 3.4% | 41.0% | No | 9.4 | 21,190 | 14,810 | 0 | 3,390.00 | -48.50 | 3,341.50 |
| PPO v1 | 1,406,000 | 75.8% | 81.0% | No | 10.1 | 17,579 | 15,033 | 3,388 | 3,515.00 | -923.20 | 2,591.80 |
| Do nothing | 1,184,800 | 0.0% | 0.0% | Yes | 8.2 | 36,000 | 0 | 0 | 2,962.00 | 0.00 | 2,962.00 |
| Request a coupon every day | 1,377,000 | 93.8% | 98.0% | No | 11.1 | 21,026 | 0 | 14,974 | 3,442.50 | -1,137.40 | 2,305.10 |
| Random outreach | 1,382,800 | 74.0% | 81.0% | No | 10.4 | 19,749 | 8,130 | 8,121 | 3,457.00 | -882.90 | 2,574.10 |
| Selective weekly outreach | 1,255,100 | 0.0% | 0.0% | Yes | 9.1 | 30,000 | 1,920 | 4,080 | 3,137.75 | 0.00 | 3,137.75 |

PPO v2's mean profit difference from PPO v1 was -50,000 KRW.
PPO v2 met the opt-out limit in 11/12 windows.
Windows above the limit, by start date: 2025-09-28 (41%).

PPO v2's mean 30-day profit difference from selective weekly outreach was +100,900 KRW.

## Results by season

Each evaluation window is grouped by its midpoint date in Seoul.

| Season | Policy | Mean profit (KRW) | Worst opt-outs |
| --- | --- | ---: | ---: |
| Winter | PPO v2 | 1,393,600 | 0.0% |
| Winter | PPO v1 | 1,440,400 | 79.0% |
| Winter | Selective weekly outreach | 1,274,000 | 0.0% |
| Spring | PPO v2 | 1,350,400 | 0.0% |
| Spring | PPO v1 | 1,390,000 | 77.0% |
| Spring | Selective weekly outreach | 1,256,000 | 0.0% |
| Summer | PPO v2 | 1,296,000 | 0.0% |
| Summer | PPO v1 | 1,354,000 | 76.0% |
| Summer | Selective weekly outreach | 1,228,800 | 0.0% |
| Autumn | PPO v2 | 1,384,000 | 41.0% |
| Autumn | PPO v1 | 1,439,600 | 81.0% |
| Autumn | Selective weekly outreach | 1,261,600 | 0.0% |
