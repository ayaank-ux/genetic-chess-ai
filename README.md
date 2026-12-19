# Genetic Chess AI

Genetic Chess AI is a chess engine that improves through evolution. Every engine searches for moves the same way, but each has its own genome: a set of 12 weights that decide how much it values material, piece activity, center control, pawn structure and king safety when judging a position. Genomes play chess against each other, and those that win the most  are more likely to pass their weights on to the next generation, with small random changes mixed in. Over many generations, the genomes shift toward weightings that win more games. To track progress, the best genome of each generation can also be tested against reference opponents like the baseline engine and Stockfish.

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

- **Choosing a move:** The engine uses minimax to look ahead, assuming the opponent will play their best reply. It scores positions using 12 features covering material, piece activity, center control, pawn structure and king safety. Alpha-beta pruning skips lines that can’t change the decision.
- **Training:** All players use the same search but give different weights to those features. They play each other, a fixed baseline and past champions from both sides of the board. Wins earn one point and draws earn half a point.
- **Building the next generation:** The best players carry over unchanged (elitism). Tournament selection picks the highest scorer from a random group for each parent. Uniform crossover gives each parent a 50% chance of passing on any given weight. Gaussian mutation adds small random changes, with a separate scale and limits for each adjustable weight.
- **Measuring progress:** Each generation’s champion plays the baseline, past champions and optionally Stockfish on openings reserved for benchmarking. These games don’t affect parent selection.

## Getting Started

Install Python 3.12+ and [uv](https://docs.astral.sh/uv/), then install the dependencies.

```bash
uv sync --locked
```

## Training the AI

**Default settings**

```bash
uv run genetic-chess-ai train --output runs/training
```

**Custom settings**

```bash
uv run genetic-chess-ai train --output runs/custom \
  --population 12 \
  --generations 10 \
  --elites 2 \
  --tournament-size 3 \
  --mutation-rate 0.3 \
  --mutation-scale 1.0 \
  --mutation-only \
  --depth 2 \
  --max-plies 160 \
  --pairing-rounds 1 \
  --archive-size 2 \
  --benchmark-openings 2 \
  --seed 42
```

**View all available options**

```bash
uv run genetic-chess-ai train --help
uv run genetic-chess-ai resume --help
```
