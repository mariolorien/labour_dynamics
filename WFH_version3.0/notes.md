# Simulation Run Flags & Usage Guide

## Flags Overview

| Flag           | Description                                                 |
|----------------|-------------------------------------------------------------|
| `--nogui`      | Runs the simulation without the Tkinter GUI (headless mode) |
| `--normal`     | Runs a single standard simulation with firms and workers    |
| `--montecarlo` | Runs a Monte Carlo batch of simulations                     |
| `--cycles N`   | Sets the number of simulation cycles per run                |
| `--runs M`     | Sets the number of Monte Carlo repetitions                  |
| `--seedlist`   | Optional: Provide seeds for reproducibility                 

## `--seedlist` Usage Examples

| Mode            | `--seedlist` Usage           | Example Command                                               | Notes                                                               |
|------------------|------------------------------|----------------------------------------------------------------|---------------------------------------------------------------------|
| `--normal`       | Pass **1 seed only**         | `--normal --cycles 5 --seedlist 43335`                         | ✅ Only the **first** seed is used for the simulation.              |
| `--montecarlo`   | Pass **1 seed per run**      | `--montecarlo --runs 3 --cycles 5 --seedlist 111 222 333`      | ✅ Must provide as many seeds as `--runs`.                          |
| `--montecarlo`   | No `--seedlist` passed       | `--montecarlo --runs 3 --cycles 5`                             | 🔄 Seeds are auto-generated and saved to `output/seeds_used.    txt`.              |

---

## Common Run Commands

### 🟢 Run 1 simulation (headless), 10 cycles
```bash
python3 mainslr.py --nogui --normal --cycles 10


Run 1 simulation (headless), 10 cycles:
python3 mainslr.py --nogui --normal --cycles 10


Run Monte Carlo: 100 runs, each with 5 cycles:
python3 mainslr.py --nogui --montecarlo --runs 100 --cycles 5


Run single simulation with GUI:
python3 mainslr.py --normal --cycles 10


To Run on Caffeinate mode 
caffeinate -i python3 mainslr.py --normal --nogui --cycles 100

To run with a seeded list 
python mainslr.py --normal --nogui --cycles 4 --seedlist 2 34 56 8

python mainslr.py --montecarlo --nogui --runs 2 --cycles 2



