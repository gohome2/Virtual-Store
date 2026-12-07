"""Train and evaluate PPO v2 for Yeouido Riverside Café."""

import argparse
import csv
import json
import os
from datetime import timedelta
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from config import EPISODE_DAYS, MAX_OPT_OUT_SHARE, RESULTS_DIR
from env import OBSERVATION_FIELDS, CafeEnv
from reward_v2 import RewardTerms, reward_terms, reward_v2
from simulate import BASELINES, POLICY_LABELS, evaluate_policy

# Keep the v1 training settings for a like-for-like reward comparison.
TRAINING_SEED = 42
TRIAL_STEPS = 2_048
TRAINING_STEPS = 60_416
ROLLOUT_STEPS = 512
BATCH_SIZE = 64
SAMPLE_STEPS = 1_000
ROLLING_EPISODES = 50
MODEL_PATH = RESULTS_DIR / "models" / "v2.zip"
SEASON_NAMES = ("Winter", "Spring", "Summer", "Autumn")


class TrainingRecords(BaseCallback):
    def __init__(self):
        super().__init__()
        self.learning_curve = []
        self.experiences = []
        self.episode_reward = 0.0
        self.episode_profit_krw = 0

    def _on_step(self):
        info = self.locals["infos"][0]
        reward = float(self.locals["rewards"][0])
        self.episode_reward += reward
        self.episode_profit_krw += info["profit_krw"]
        if len(self.experiences) < SAMPLE_STEPS:
            state = self.locals["obs_tensor"][0].cpu().tolist()
            next_state = info.get("terminal_observation", self.locals["new_obs"][0]).tolist()
            self.experiences.append((
                self.num_timesteps, info["customer_id"], info["date"],
                json.dumps(dict(zip(OBSERVATION_FIELDS, state, strict=True))),
                info["requested_action"], reward,
                json.dumps(dict(zip(OBSERVATION_FIELDS, next_state, strict=True))),
            ))
        if bool(self.locals["dones"][0]):
            # Reward terms are in hundredths of a point. PPO passes float32 rewards.
            self.learning_curve.append((self.num_timesteps, round(self.episode_reward, 2), self.episode_profit_krw))
            self.episode_reward = 0.0
            self.episode_profit_krw = 0
        return True

    def save(self):
        with (RESULTS_DIR / "experience_sample_v2.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["step", "customer_id", "date", "state", "action", "reward", "next_state"])
            writer.writerows(self.experiences)

        averaged = []
        for index, (step, reward, profit) in enumerate(self.learning_curve):
            recent = self.learning_curve[max(0, index + 1 - ROLLING_EPISODES):index + 1]
            averaged.append((step, reward, profit, mean(row[1] for row in recent), mean(row[2] for row in recent)))
        with (RESULTS_DIR / "learning_curve_v2.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["training_step", "episode_reward", "episode_profit_krw",
                             "rolling_mean_reward", "rolling_mean_profit_krw"])
            writer.writerows(averaged)

        with TemporaryDirectory() as cache:
            os.environ.setdefault("MPLCONFIGDIR", cache)
            import matplotlib

            matplotlib.use("Agg")
            from matplotlib import pyplot as plt

            steps, _, _, mean_reward, mean_profit = zip(*averaged, strict=True)
            fig, (reward_axis, profit_axis) = plt.subplots(2, sharex=True, figsize=(9, 6), layout="constrained")
            fig.suptitle(f"PPO v2 · {ROLLING_EPISODES}-episode trailing means per {EPISODE_DAYS}-day customer")
            reward_axis.plot(steps, mean_reward, color="#15665a")
            reward_axis.set_ylabel("Total reward (points)")
            profit_axis.plot(steps, mean_profit, color="#345b83")
            profit_axis.set(xlabel="Training steps", ylabel="Contribution profit (KRW)")
            for axis in (reward_axis, profit_axis):
                axis.grid(alpha=0.25)
            fig.savefig(RESULTS_DIR / "learning_curve_v2.png", dpi=160)
            plt.close(fig)


def _ppo_policy(model):
    def choose(observation, _day_index, _rng):
        action, _ = model.predict(observation, deterministic=True)
        return action.item()

    return choose


def _evaluate_with_terms(policy, log_path=None):
    profit_points = 0.0
    risk_penalty = 0.0

    def score(info):
        nonlocal profit_points, risk_penalty
        terms = reward_terms(info)
        profit_points += terms.profit
        risk_penalty += terms.risk_penalty
        return terms.total

    env = CafeEnv(reward_fn=score)
    try:
        metrics = evaluate_policy(env, policy, log_path)
    finally:
        env.close()
    return metrics, RewardTerms(profit_points, risk_penalty)


def _summary_v2(rows):
    ppo_metrics, _ = rows["PPO v2"]
    reference_label = POLICY_LABELS["selective_outreach"]
    weekly_metrics, _ = rows[reference_label]
    periods = len(ppo_metrics.windows)
    lines = [
        "# PPO v2 evaluation",
        "",
        f"All policies used the same {periods} held-out {EPISODE_DAYS}-day windows, customers and seeds. "
        f"The opt-out limit is {MAX_OPT_OUT_SHARE:.0%} in each window.",
        "Profit here covers the outreach cohort only. The store-wide replay also includes assumed walk-in sales. Reward points and executed action counts "
        "are totals across all windows. Every policy is scored with the v2 formula for comparison. "
        "The profit term on the PPO v1 row also gives its original v1 reward total.",
        "",
        f"| Policy | Mean {EPISODE_DAYS}-day profit (KRW) | Mean opt-outs | Worst opt-outs | Meets limit | "
        "Mean daily visitors | Nothing | Messages | Coupons | Profit term (points) | "
        "Risk penalty (points) | V2 total (points) |",
        "| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, (metric, terms) in rows.items():
        within_limit = "Yes" if metric.worst_opt_out_share <= MAX_OPT_OUT_SHARE else "No"
        actions = metric.executed_actions
        lines.append(
            f"| {name} | {metric.average_profit_krw:,.0f} | {metric.average_opt_out_share:.1%} | "
            f"{metric.worst_opt_out_share:.1%} | {within_limit} | {metric.average_daily_visitors:.1f} | "
            f"{actions['nothing']:,} | {actions['message']:,} | {actions['coupon']:,} | "
            f"{terms.profit:,.2f} | {terms.risk_penalty:,.2f} | {terms.total:,.2f} |"
        )

    delta_v1 = ppo_metrics.average_profit_krw - rows["PPO v1"][0].average_profit_krw
    breaches = [window for window in ppo_metrics.windows if window.opt_out_share > MAX_OPT_OUT_SHARE]
    lines.extend((
        "",
        f"PPO v2's mean profit difference from PPO v1 was {delta_v1:+,.0f} KRW.",
        f"PPO v2 met the opt-out limit in {periods - len(breaches)}/{periods} windows.",
    ))
    if breaches:
        dates = ", ".join(f"{window.start_date:%Y-%m-%d} ({window.opt_out_share:.0%})" for window in breaches)
        lines.append(f"Windows above the limit, by start date: {dates}.")
    delta = ppo_metrics.average_profit_krw - weekly_metrics.average_profit_krw
    lines.extend((
        "",
        f"PPO v2's mean {EPISODE_DAYS}-day profit difference from selective weekly outreach was {delta:+,.0f} KRW.",
        "",
        "## Results by season",
        "",
        "Each evaluation window is grouped by its midpoint date in Seoul.",
        "",
        "| Season | Policy | Mean profit (KRW) | Worst opt-outs |",
        "| --- | --- | ---: | ---: |",
    ))
    seasonal_windows = {season: {} for season in SEASON_NAMES}
    for label in ("PPO v2", "PPO v1", reference_label):
        metric, _ = rows[label]
        for window in metric.windows:
            midpoint = window.start_date + timedelta(days=EPISODE_DAYS // 2)
            season = SEASON_NAMES[(midpoint.month % 12) // 3]
            seasonal_windows[season].setdefault(label, []).append(window)
    for season, comparisons in seasonal_windows.items():
        for label, windows in comparisons.items():
            lines.append(
                f"| {season} | {label} | {mean(window.profit_krw for window in windows):,.0f} | "
                f"{max(window.opt_out_share for window in windows):.1%} |"
            )
    return "\n".join(lines) + "\n"


def evaluate_v2(model):
    v1_model = PPO.load(RESULTS_DIR / "models" / "v1.zip", device="cpu")
    policies = {
        "PPO v2": _ppo_policy(model),
        "PPO v1": _ppo_policy(v1_model),
        **{POLICY_LABELS[key]: policy for key, policy in BASELINES.items()},
    }
    log_file = RESULTS_DIR / "logs" / "ppo_v2.csv"
    summary_file = RESULTS_DIR / "summary_v2.md"
    history_file = RESULTS_DIR / "run_history.csv"
    with TemporaryDirectory(dir=RESULTS_DIR) as staging:
        log = Path(staging) / log_file.name
        summary = Path(staging) / summary_file.name
        rows = {
            label: _evaluate_with_terms(policy, log if label == "PPO v2" else None)
            for label, policy in policies.items()
        }
        summary.write_text(_summary_v2(rows), encoding="utf-8")
        if history_file.is_file():
            with history_file.open(encoding="utf-8", newline="") as stream:
                history = csv.DictReader(stream)
                versions = {row["version"]: row for row in history}
                fields = history.fieldnames
            metric, _ = rows["PPO v2"]
            within_limit = sum(window.opt_out_share <= MAX_OPT_OUT_SHARE for window in metric.windows)
            versions["v2"].update({
                "mean_profit_krw": f"{metric.average_profit_krw:.0f}",
                "mean_opt_out_share": f"{metric.average_opt_out_share:.1%}",
                "worst_opt_out_share": f"{metric.worst_opt_out_share:.1%}",
                "windows_within_limit": within_limit,
                "evaluation_windows": len(metric.windows),
                "decision": ("Meets limit; review acceptance" if within_limit == len(metric.windows)
                             else "Reverted; exceeds the 5% opt-out limit"),
            })
            staged_history = Path(staging) / history_file.name
            with staged_history.open("w", encoding="utf-8", newline="") as stream:
                history_writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
                history_writer.writeheader()
                history_writer.writerows(versions.values())
            staged_history.replace(history_file)
        log_file.parent.mkdir(exist_ok=True)
        log.replace(log_file)
        summary.replace(summary_file)

    metrics, _ = rows["PPO v2"]
    print(f"PPO v2 mean {EPISODE_DAYS}-day profit was ₩{metrics.average_profit_krw:,.0f}.")
    print(f"Worst evaluation window opt-out share was {metrics.worst_opt_out_share:.1%}.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--trial", action="store_true", help="check a short run and report its speed")
    mode.add_argument("--evaluate-only", action="store_true", help="evaluate the saved v2 model")
    args = cli.parse_args()
    torch.set_num_threads(1)

    if args.evaluate_only:
        if not MODEL_PATH.is_file():
            raise SystemExit("Train PPO v2 with menu item 3 to create results/models/v2.zip.")
        evaluate_v2(PPO.load(MODEL_PATH, device="cpu"))
        return

    env = CafeEnv(reward_fn=reward_v2)
    try:
        model = PPO("MlpPolicy", env, n_steps=ROLLOUT_STEPS, batch_size=BATCH_SIZE, seed=TRAINING_SEED, device="cpu")
        records = TrainingRecords()
        started = perf_counter()
        model.learn(total_timesteps=TRIAL_STEPS if args.trial else TRAINING_STEPS, callback=records)
        elapsed = perf_counter() - started
        milliseconds = elapsed / model.num_timesteps * 1000
        print(f"PPO on CPU ran {model.num_timesteps:,} steps in {elapsed:.2f} s ({milliseconds:.2f} ms per step).")
        if args.trial:
            forecast = elapsed / model.num_timesteps * TRAINING_STEPS
            print(f"Estimated training time for {TRAINING_STEPS:,} main steps: {forecast:.0f} s, plus evaluation.")
            return
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        model.save(MODEL_PATH)
        records.save()
        evaluate_v2(model)
    finally:
        env.close()


if __name__ == "__main__":
    main()
