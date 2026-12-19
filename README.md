# Genetic Chess AI

I built this Python chess engine to see whether self-play could improve how it evaluates a position. For example, is it worth giving up a pawn to get more of your pieces into play? A genetic algorithm uses game results to tune how much the engine values each side of that trade-off.

## How it works

```text
Baseline weights + mutated copies
        ↓
Current population ←─────────────────────────────┐
        ↓                                        │
Training games (both colors)                     │
        ↓                                        │
Training scores                                  │
        ├── Top scorer → Champion benchmarks     │
        │                                        │
        └── Build the next generation ───────────┘
              ├── Keep the top players unchanged
              └── Select parents → Crossover → Mutation
```

- **Choosing a move.** The engine uses minimax to look ahead, assuming the opponent will play their best reply. It scores positions using 12 features covering material, piece activity, center control, pawn structure and king safety. Alpha-beta pruning skips lines that can’t change the decision.
- **Training.** All players use the same search but give different weights to those features. They play each other, a fixed baseline and past champions from both sides of the board. Wins earn one point and draws earn half a point.
- **Building the next generation.** The best players carry over unchanged (elitism). Tournament selection picks the highest scorer from a random group for each parent. Uniform crossover gives each parent a 50% chance of passing on any given weight. Gaussian mutation adds small random changes, with a separate scale and limits for each adjustable weight.
- **Measuring progress.** Each generation’s champion plays the baseline, past champions and optionally Stockfish on openings reserved for benchmarking. These games don’t affect parent selection.

Automated tests cover board evaluation, search, crossover and mutation. They also verify that resuming training produces the same results as an uninterrupted run.

## Run it

Install Python 3.12+ and [uv](https://docs.astral.sh/uv/), then run these commands from the project folder to see the engine’s preferred opening move.

```bash
uv sync --locked
uv run genetic-chess-ai evaluate --depth 2
```

The move `d2d4` means the pawn moves from d2 to d4.

Train four players for two generations. Use a fresh directory for each `--output`.

```bash
uv run genetic-chess-ai train --output runs/demo --population 4 --elites 1 --generations 2 --depth 1
```

The latest champion’s weights are in `runs/demo/champion.json`. Play it as White against the baseline, then benchmark it with both colors across four openings.

```bash
uv run genetic-chess-ai play --white runs/demo/champion.json --output runs/game
uv run genetic-chess-ai benchmark --genome runs/demo/champion.json --output runs/benchmark
```

You can replay the game by opening `runs/game/game.pgn` in a chess viewer.

To benchmark against [Stockfish](https://stockfishchess.org/download/), add `--stockfish /path/to/stockfish` to the benchmark command and change the output directory.

```bash
# Train for two more generations
uv run genetic-chess-ai resume runs/demo --generations 2

# Run the tests
uv run pytest
```
