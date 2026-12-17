# Equilibrium Selection in Decentralized Multi-Agent Task Allocation

`simulation.py` simulates agents choosing tasks to earn rewards. It compares two utility designs (Common Interest and Equal Share) and three learning rules (best response, approximate best response, and logit response). It measures how often agents reach a Nash equilibrium and how close their total coverage is to the best possible outcome.

## How to run

Use Python 3.10 or newer. No extra packages are needed. Open a terminal in the project folder and run:

```sh
python simulation.py --output results
```

The script creates a new folder named `results`. If it already exists, choose a different folder name.

Open `summary.csv` for the main results. The folder also contains the experiment settings (`design.json`), games and equilibria (`games.jsonl`), and individual runs (`runs.jsonl`).
