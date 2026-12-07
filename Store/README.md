# Yeouido Riverside Café

A virtual café near Yeouido Hangang Park, Seoul. A manager decides each morning whether to send each customer a menu message, a same-day coupon, or no outreach. The objective is to maximize contribution profit over 30 days while keeping opt-outs within 5% in each evaluation window.

From this folder in VS Code, run `uv sync --locked` to install the Python 3.12 environment. Double-click `run.command` on macOS or run `uv run run.py` in the terminal.

| Menu | Task |
| --- | --- |
| 1 | Run environment validation with four test policies. |
| 2 | Run a short PPO v2 trial and report its speed. |
| 3 | Train PPO v2, evaluate it on the fixed windows, and export its replay. |
| 4 | Re-evaluate the saved v2 model on the same windows and refresh its replay. |

Use `uv run check.py` to verify customer traits. After menu item 1, run `uv run python -m http.server 8000 --bind 127.0.0.1 --directory public` and open [the local replay](http://127.0.0.1:8000) in a browser.

Vercel serves the saved replay from `Store/public`. When importing the repository, leave Root Directory at the repository root. Existing projects rooted at `Store` or `Store/public` also read a `vercel.json` from their selected directory. Each configuration skips installation and serves the replay files directly.

The replay's Episode menu labels the season and start date. Trees and ground colors follow each day's calendar season. The page opens with PPO v2 (the last attempt) against PPO v1. The results card shows both records’ profit and opt-outs. Use the Profit, Daily reward and Training tabs to inspect them. Training and reward charts follow the replayed record. The scene illustrates recorded visits, using assumed arrival and seating times across 14 two-seat tables.

Menu item 3 writes the model to `results/models/v2.zip`. The learning curve in `results/learning_curve_v2.csv` records total reward in points and contribution profit in KRW for each completed customer episode. V2 exceeded 5% opt-outs in one window, so the active reward returns to v1. Menu items 2–4 still reproduce and evaluate the archived v2 experiment. `results/summary_v2.md` compares PPO v2, PPO v1 and the four test rules on café profit, opt-outs, action counts and the two v2 reward terms.

`project_spec.md` records the model and assumptions. The `data/` folder contains the synthetic customer profiles, their price sensitivity estimates, and daily rain and calendar inputs. `results/` contains the latest summaries, action logs, one comparison row per reward version in `run_history.csv`, and individual run events in `run_events.csv`. `public/` contains the replay and the data used to draw it.

The 100 synthetic profiles come from [NVIDIA Nemotron-Personas-Korea](https://huggingface.co/datasets/nvidia/Nemotron-Personas-Korea) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with English summaries added. Rainfall comes from [Open-Meteo's ERA5 archive](https://open-meteo.com/en/docs/historical-weather-api). [Python Holidays](https://holidays.readthedocs.io/en/latest/) supplies the Korean public holiday calendar. Use `uv run make_external_factors.py` to rebuild the daily inputs.
