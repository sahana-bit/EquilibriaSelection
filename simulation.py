#Simulating Coverage games and studying equilibria - Game theory

import argparse
import csv
import json
import math
import random
from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import fmean, pstdev


@dataclass(frozen=True)
class Game:
    values: tuple[int, ...]
    actions: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class Setting:
    name: str
    agents: int = 3
    tasks: int = 4
    distribution: str = "uniform"
    access: float = 0.75
    action_set_size: int | None = None


SETTINGS = (
    Setting("baseline"),
    Setting("agents2", agents=2),
    Setting("agents4", agents=4),
    Setting("low_variation", distribution="narrow"),
    Setting("high_variation", distribution="skewed"),
    Setting("access50", access=0.5),
    Setting("access100", access=1.0),
    *(Setting(f"agents{n}_access{int(p * 100)}", agents=n, access=p)
      for n, p in product((2, 4), (0.5, 1.0))),
    *(Setting(f"agents{n}_tasks{m}", agents=n, tasks=m, action_set_size=2)
      for n, m in product((2, 3, 4), (2, 3, 4, 5))),
)

EXAMPLES = {
    "common_interest_example": Game((1, 4, 2), ((0, 1), (1, 2))),
    "equal_share_example": Game((4, 1), ((0, 1), (0, 1))),
}
UTILITIES = ("common_interest", "equal_share")
METHODS = (
    ("br", 0.0),
    *(("abr", epsilon) for epsilon in (0.0, 0.05, 0.15, 0.30)),
    *(("logit", temperature) for temperature in (0.01, 0.05, 0.15, 0.30)),
)
RQ2_METRICS = ("window_normalized_welfare", "window_ne_fraction", "welfare_delta_vs_br")


def generate_game(setting, rng):
    values = {
        "uniform": lambda: rng.randint(1, 100),
        "narrow": lambda: rng.randint(40, 60),
        "skewed": lambda: 100 if rng.random() < 0.2 else 5,
    }
    task_values = tuple(values[setting.distribution]() for _ in range(setting.tasks))
    while setting.distribution == "skewed" and len(set(task_values)) == 1:
        task_values = tuple(values["skewed"]() for _ in range(setting.tasks))
    size = setting.action_set_size
    if size is None:
        size = max(1, math.floor(setting.tasks * setting.access + 0.5))
    return Game(
        task_values,
        tuple(tuple(sorted(rng.sample(range(setting.tasks), size)))
              for _ in range(setting.agents)),
    )


class Analysis:
    def __init__(self, game, utility):
        self.game = game
        self.welfare = {}
        self.br = {}
        self.responses = {}
        for allocation in product(*game.actions):
            self.welfare[allocation] = sum(game.values[t] for t in set(allocation))
            moves, responses = [], []
            for agent, actions in enumerate(game.actions):
                others = Counter(allocation)
                others[allocation[agent]] -= 1
                if utility == "common_interest":
                    # Welfare from other agents is constant across these actions.
                    scores = [game.values[t] if others[t] == 0 else 0 for t in actions]
                else:
                    scores = [Fraction(game.values[t], others[t] + 1) for t in actions]
                best = max(scores)
                current = allocation[agent]
                task = current if scores[actions.index(current)] == best else actions[scores.index(best)]
                moves.append(allocation[:agent] + (task,) + allocation[agent + 1:])
                responses.append((tuple(allocation[:agent] + (t,) + allocation[agent + 1:]
                                        for t in actions), tuple(best - score for score in scores)))
            self.br[allocation] = tuple(moves)
            self.responses[allocation] = tuple(responses)
        self.optimum = max(self.welfare.values())
        self.equilibria = {state for state, moves in self.br.items()
                          if all(move == state for move in moves)}

    def normalize(self, welfare):
        return welfare / self.optimum if self.optimum else 1.0

    def transitions(self, state):
        return {target: Fraction(count, len(self.game.actions))
                for target, count in Counter(self.br[state]).items()}

    def absorption(self):
        @lru_cache(maxsize=None)
        def solve(state):
            if state in self.equilibria:
                return {state: Fraction(1)}
            counts = Counter(self.br[state])
            counts.pop(state, None)
            exits = sum(counts.values())
            result = Counter()
            for target, count in counts.items():
                for equilibrium, probability in solve(target).items():
                    result[equilibrium] += Fraction(count, exits) * probability
            return dict(result)

        return {state: solve(state) for state in self.welfare}

    def policy(self, method, parameter):
        if method == "br":
            return self.br
        policy = {}
        for state, responses in self.responses.items():
            if method == "abr":
                policy[state] = tuple(
                    tuple(move for move, gap in zip(moves, gaps) if gap <= parameter)
                    for moves, gaps in responses
                )
            else:
                rows = []
                for moves, gaps in responses:
                    cumulative = []
                    total = 0.0
                    for gap in gaps:
                        total += math.exp(-float(gap) / parameter)
                        cumulative.append(total)
                    rows.append((moves, cumulative))
                policy[state] = tuple(rows)
        return policy


def simulate(analysis, policy, method, start, schedule, rng, burn_in, record_trace=False):
    from bisect import bisect_right

    state = start
    equilibria = analysis.equilibria
    convergence = 0 if method == "br" and state in equilibria else None
    welfare_sum = visits = 0
    trace = [analysis.welfare[state]] if record_trace else None
    for update, agent in enumerate(schedule, 1):
        if method != "br" or convergence is None:
            decision = policy[state][agent]
            if method == "br":
                state = decision
                if state in equilibria:
                    convergence = update
            elif method == "abr":
                state = rng.choice(decision)
            else:
                moves, cumulative = decision
                index = bisect_right(cumulative, rng.random() * cumulative[-1])
                state = moves[min(index, len(moves) - 1)]
        if trace is not None:
            trace.append(analysis.welfare[state])
        if update > burn_in:
            welfare_sum += analysis.welfare[state]
            visits += state in equilibria
    window = len(schedule) - burn_in
    return {
        "start": start,
        "terminal": state,
        "convergence_updates": convergence,
        "inefficient_equilibrium": (analysis.welfare[state] < analysis.optimum
                                    if convergence is not None else None),
        "window_normalized_welfare": analysis.normalize(welfare_sum / window),
        "window_ne_fraction": visits / window,
        **({"welfare_trace": trace} if record_trace else {}),
    }


def bootstrap_ci(values, rng):
    if not values:
        return "", "", ""
    mean = fmean(values)
    if len(values) < 2:
        return mean, "", ""
    count = len(values)
    samples = sorted(fmean(rng.choices(values, k=count)) for _ in range(2000))
    return mean, samples[50], samples[1949]


def run_setting(setting, args, game_file, run_file, summary, examples=False):
    games_rng = random.Random(f"{args.seed}/{setting.name}/games")
    aggregate = {}
    for game_id in range(args.games if not examples else 1):
        game = EXAMPLES[setting.name] if examples else generate_game(setting, games_rng)
        rng = random.Random(f"{args.seed}/{setting.name}/{game_id}/starts")
        starts = [tuple(rng.choice(actions) for actions in game.actions) for _ in range(args.runs)]
        schedules = [tuple(rng.randrange(len(game.actions)) for _ in range(args.iterations))
                     for _ in starts]
        by_utility = {}
        inefficient_ne = {}
        parameter_scale = max(game.values) or 1
        for utility in UTILITIES:
            analysis = Analysis(game, utility)
            nash = sorted(analysis.equilibria)
            record = {
                "setting": setting.name, "game": game_id, "utility": utility,
                **asdict(game), "optimum": analysis.optimum,
                "parameter_scale": parameter_scale,
                "optima": [state for state, w in analysis.welfare.items() if w == analysis.optimum],
                "equilibria": [{"state": state, "welfare": analysis.welfare[state]} for state in nash],
                "best_ne": max(analysis.welfare[state] for state in nash),
                "worst_ne": min(analysis.welfare[state] for state in nash),
                "has_inefficient_ne": any(analysis.welfare[state] < analysis.optimum for state in nash),
                "value_cv": pstdev(game.values) / fmean(game.values) if any(game.values) else 0.0,
                "realized_access": fmean(map(len, game.actions)) / len(game.values),
            }
            inefficient_ne[utility] = record["has_inefficient_ne"]
            if len(game.actions) <= 3 and len(game.values) <= 4:
                absorption = analysis.absorption()
                record["br_graph"] = [
                    {"start": state,
                     "transitions": [[target, str(prob)] for target, prob in analysis.transitions(state).items()],
                     "absorption": [[eq, str(prob)] for eq, prob in probabilities.items()]}
                    for state, probabilities in absorption.items()
                ]
                record["uniform_start_basin"] = [
                    [eq, str(sum(row.get(eq, 0) for row in absorption.values()) / len(absorption))]
                    for eq in nash
                ]
            for method, parameter in METHODS:
                raw_parameter = Fraction(str(parameter)) * parameter_scale
                policy = analysis.policy(method, raw_parameter)
                rows = []
                for run_id, (start, schedule) in enumerate(zip(starts, schedules)):
                    response_rng = random.Random(
                        f"{args.seed}/{setting.name}/{game_id}/{run_id}/{utility}/{method}/{parameter}"
                    )
                    row = simulate(analysis, policy, method, start, schedule, response_rng,
                                   args.burn_in, args.trace)
                    rows.append(row)
                    run_file.write(json.dumps({
                        "setting": setting.name, "game": game_id, "utility": utility,
                        "method": method, "parameter": parameter, "parameter_raw": float(raw_parameter),
                        "run": run_id, **row,
                    }) + "\n")
                metrics = {key: fmean(row[key] for row in rows)
                           for key in ("window_normalized_welfare", "window_ne_fraction")}
                if method == "br":
                    converged = [row for row in rows if row["convergence_updates"] is not None]
                    starts_seen = Counter(row["start"] for row in rows)
                    hits = Counter((row["start"], row["terminal"]) for row in converged)
                    record["br_empirical_by_start"] = [
                        {"start": start, "runs": count,
                         "hits": [[eq, hits[start, eq]] for eq in nash if hits[start, eq]]}
                        for start, count in sorted(starts_seen.items())
                    ]
                    metrics["br_convergence_rate"] = len(converged) / len(rows)
                    metrics["br_inefficient_hit_rate"] = sum(
                        row["inefficient_equilibrium"] for row in converged
                    ) / len(rows)
                    if converged:
                        metrics["br_updates_given_convergence"] = fmean(
                            row["convergence_updates"] for row in converged
                        )
                        metrics["br_terminal_welfare_given_convergence"] = fmean(
                            analysis.normalize(analysis.welfare[row["terminal"]]) for row in converged
                        )
                    metrics["has_inefficient_ne"] = float(record["has_inefficient_ne"])
                    metrics["best_ne_normalized"] = analysis.normalize(record["best_ne"])
                    metrics["worst_ne_normalized"] = analysis.normalize(record["worst_ne"])
                else:
                    baseline = by_utility[utility, "br", 0.0]["window_normalized_welfare"]
                    metrics["welfare_delta_vs_br"] = metrics["window_normalized_welfare"] - baseline
                by_utility[utility, method, parameter] = metrics
            game_file.write(json.dumps(record) + "\n")
        for (utility, method, parameter), metrics in by_utility.items():
            if utility == "equal_share":
                common = by_utility["common_interest", method, parameter]
                metrics["welfare_delta_vs_common_interest"] = (
                    metrics["window_normalized_welfare"] - common["window_normalized_welfare"]
                )
            for metric, value in metrics.items():
                key = (utility, method, parameter, metric)
                aggregate.setdefault((*key, "all_games"), []).append(value)
                if metric in RQ2_METRICS:
                    subset = aggregate.setdefault((*key, "inefficient_ne"), [])
                    if inefficient_ne[utility]:
                        subset.append(value)

    ci_rng = random.Random(f"{args.seed}/{setting.name}/bootstrap")
    for (utility, method, parameter, metric, cohort), values in aggregate.items():
        summary.writerow((setting.name, utility, method, parameter, metric, cohort, len(values),
                          *bootstrap_ci(values, ci_rng)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choices = {setting.name: setting for setting in SETTINGS}
    choices.update({name: Setting(name) for name in EXAMPLES})
    parser.add_argument("--setting", action="append", choices=choices,
                        help="Repeat to select settings. Defaults to all settings and examples.")
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--burn-in", type=int, default=750)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--trace", action="store_true", help="Include per-update welfare in runs.jsonl.")
    args = parser.parse_args()
    if min(args.games, args.runs, args.iterations) < 1 or not 0 <= args.burn_in < args.iterations:
        parser.error("Games and runs must be positive and 0 <= burn-in < iterations.")
    settings = [choices[name] for name in dict.fromkeys(args.setting or choices)]
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {**vars(args), "output": str(args.output),
                "settings": [asdict(setting) for setting in settings], "methods": METHODS,
                "parameter_units": "fraction of the largest task value (scale 1 if all values are zero)"}
    (args.output / "design.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with (
        (args.output / "games.jsonl").open("w", encoding="utf-8") as game_file,
        (args.output / "runs.jsonl").open("w", encoding="utf-8") as run_file,
        (args.output / "summary.csv").open("w", encoding="utf-8", newline="") as summary_file,
    ):
        summary = csv.writer(summary_file)
        summary.writerow(("setting", "utility", "method", "parameter", "metric", "cohort",
                          "games", "mean", "ci95_low", "ci95_high"))
        for setting in settings:
            run_setting(setting, args, game_file, run_file, summary, setting.name in EXAMPLES)


if __name__ == "__main__":
    main()
