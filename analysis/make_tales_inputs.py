#!/usr/bin/env python3
"""Write NeMo Gym input rows for TALES games: the evaluation set, or other instances of the same games.

Run it with the Python of the tales resources server's venv, because the game list lives in the
`tales` package (tale-suite), not in this repo:

    ~/Gym/resources_servers/tales/.venv/bin/python analysis/make_tales_inputs.py --output tales_inputs.jsonl

--set eval (default) is the 122-game evaluation: one row per game, one fixed seed.
--set dev and --set train point at OTHER instances of the same game families, never the evaluated one:
the tales server picks an instance with `seed % number_of_instances`, so a small seed is an index.
  textworld (cooking, 20 games per level)   eval = index 1   dev = 16..19   train = 2..15
  textworld_express (test seeds)            eval = seed % n  dev = 3 other indices   train = the next 40
  alfworld (13-35 games per task)           eval = seed % n  dev = 1 other index     train = the rest
  scienceworld                              eval = split test   dev = split valid    train = split train
Jericho games are single fixed stories, so they have no other instance and are left out.

Each row is a pointer (framework, task_no, split, seed) that the tales server resolves in reset().
`game` and `max_episode_steps` are extra keys: the first is for our analysis, the second sets the step budget.
"""
import argparse
import importlib
import json

FRAMEWORKS = ["textworld", "textworld_express", "alfworld", "scienceworld", "jericho"]

# TALES' zero-shot prompt, as shipped in NeMo Gym's resources_servers/tales/data/example.jsonl
SYSTEM_PROMPT = (
    "You are playing a text-based game and your goal is to finish it with the highest score. "
    "Upon reading the text observation, provide a *single* short phrase to interact with the game, "
    "e.g. `get lamp` (without the backticks). When stuck, try using the `help` command to see what "
    "commands are available."
)


def instance_count(fw: str, task_no: int, name: str, split: str) -> int:
    """How many instances the tales server can pick from for this game (it uses seed % this number)."""
    if fw == "textworld":
        from tales.textworld import textworld_data
        return len(textworld_data.get_cooking_game(task_no + 1))
    if fw == "alfworld":
        from tales.alfworld import TASK_TYPES, alfworld_data
        return len(alfworld_data.get_alfworld_game(TASK_TYPES[task_no % len(TASK_TYPES)], "seen" if task_no < len(TASK_TYPES) else "unseen"))
    if fw == "textworld_express":
        return TWX_TEST_SEEDS
    raise ValueError(fw)


TWX_TEST_SEEDS = 0  # filled in main()


def other_instances(fw, task_no, name, which, eval_seed, per_game):
    """(split, seed) pairs for --set dev/train."""
    if fw == "scienceworld":  # the server forwards `split`; variations of the three splits are disjoint
        split = "valid" if which == "dev" else "train"
        return [(split, i) for i in range(per_game)]
    n = instance_count(fw, task_no, name, "test")
    taken = eval_seed % n
    free = [i for i in range(n) if i != taken]
    n_dev = {"textworld": 4, "textworld_express": 3, "alfworld": 1}[fw]
    dev, train = free[-n_dev:], free[:-n_dev]
    picks = dev if which == "dev" else train
    return [("test", i) for i in picks[:per_game]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--frameworks", default=",".join(FRAMEWORKS))
    ap.add_argument("--seed", type=int, default=20241001, help="game seed, the same for every repeat")
    ap.add_argument("--max-episode-steps", type=int, default=100)
    ap.add_argument("--agent", default="tales_gymnasium_agent")
    ap.add_argument("--set", choices=["eval", "dev", "train"], default="eval", dest="which")
    ap.add_argument("--per-game", type=int, default=1, help="dev/train: instances per game")
    args = ap.parse_args()

    global TWX_TEST_SEEDS
    frameworks = [fw for fw in args.frameworks.split(",") if args.which == "eval" or fw != "jericho"]
    if args.which != "eval" and "textworld_express" in frameworks:
        import textworld_express as twx

        env = twx.TextWorldExpressEnv()
        TWX_TEST_SEEDS = len(env.getValidSeedsTest())
        env.close()
    n = 0
    with open(args.output, "w") as f:
        for fw in frameworks:
            envs = importlib.import_module(f"tales.{fw}").environments
            rows_fw = 0
            for task_no, (name, _version) in enumerate(envs):
                if args.which == "eval":
                    picks = [("test", args.seed)]
                else:
                    picks = other_instances(fw, task_no, name, args.which, args.seed, args.per_game)
                for split, seed in picks:
                    row = {
                        "framework": fw,
                        "task_no": task_no,
                        "game": name,
                        "split": split,
                        "seed": seed,
                        "set": args.which,
                        "max_episode_steps": args.max_episode_steps,
                        "responses_create_params": {"input": [{"role": "system", "content": SYSTEM_PROMPT}]},
                        "agent_ref": {"type": "responses_api_agents", "name": args.agent},
                    }
                    f.write(json.dumps(row) + "\n")
                    n += 1
                    rows_fw += 1
            print(f"{fw}: {len(envs)} games, {rows_fw} rows")
    print(f"wrote {n} rows to {args.output}")


if __name__ == "__main__":
    main()
