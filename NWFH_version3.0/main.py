#!/usr/bin/env python3
import argparse
import sys
import os

# Make sure no GUI backend is used by matplotlib
os.environ.setdefault("MPLBACKEND", "Agg")

from economy import Economy
from montecarlorunner import MonteCarloRunner  # uses your existing file

def _build_economy(cycles: int, seed: int | None):
    """
    Construct and initialize the economy for a headless CLI run.
    """
    econ = Economy(cycles=cycles, total_cycles=cycles, seed=seed, run_number=None)
    econ.headless = True  # ensure all components behave headless
    econ.initialize_population()
    return econ

def run_normal(cycles: int, seed: int | None):
    print(f"🟢 Starting single run with --cycles {cycles}" + (f" (seed {seed})" if seed is not None else ""))
    econ = _build_economy(cycles, seed)
    econ.run_simulation()
    print("✅ Single run completed. Outputs are in ./output")

def run_montecarlo(cycles: int, runs: int, outdir: str):
    print(f"🟢 Starting Monte Carlo with --cycles {cycles}, --runs {runs}, --outdir {outdir}")
    runner = MonteCarloRunner(num_simulations=runs, cycles=cycles, gui_reference=None, output_dir=outdir)
    runner.run_simulations()
    print(f"✅ Monte Carlo completed. Results saved under: {outdir}")

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run the Economy simulation from the terminal."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--normal", action="store_true", help="Run a single simulation")
    mode.add_argument("--montecarlo", action="store_true", help="Run multiple simulations")

    parser.add_argument("--cycles", type=int, required=True, help="Number of cycles to run")
    parser.add_argument("--runs", type=int, default=2, help="Number of runs (only for --montecarlo)")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed (only for --normal)")
    parser.add_argument("--outdir", type=str, default="mc_output", help="Output dir for Monte Carlo results")

    # ✅ No-op flag for CLI compatibility with WFH version
    parser.add_argument(
        "--nogui",
        action="store_true",
        help="No-op flag (NWFH runs headless by default; included for CLI compatibility)."
    )

    
    return parser.parse_args(argv)

def main(argv=None):
    args = parse_args(argv)

    if args.normal:
        run_normal(cycles=args.cycles, seed=args.seed)
    elif args.montecarlo:
        run_montecarlo(cycles=args.cycles, runs=args.runs, outdir=args.outdir)
    else:
        print("❌ You must pass either --normal or --montecarlo.")
        sys.exit(2)

if __name__ == "__main__":
    main()
