import argparse
import math
import os
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns  # used in a few heatmaps

from economy import Economy


class MonteCarloRunner:
    def __init__(self, num_simulations=2, cycles=2, gui_reference=None, output_dir="mc_output"):
        self.num_simulations = int(num_simulations)
        self.cycles = int(cycles)
        self.output_dir = output_dir
        self.results = []
        self.used_seeds = []

        # --- read global WFH switch
        try:
            from config import ENABLE_WFH as CFG_WFH
            self.enable_wfh = bool(CFG_WFH)
        except Exception:
            self.enable_wfh = False

        os.makedirs(self.output_dir, exist_ok=True)

    def run_simulations(self):
        last_economy = None
        for run in range(1, self.num_simulations + 1):
            seed = np.random.randint(1, 1_000_000)
            self.used_seeds.append(seed)

            print(f"\n🟢 Starting Monte Carlo Run {run}/{self.num_simulations} with seed {seed}")

            economy = Economy(cycles=self.cycles, total_cycles=self.cycles, seed=seed, run_number=run)
            economy.headless = True  # Suppress GUI/plots
            economy.initialize_population()

            economy.run_simulation()
            summary = self.extract_metrics(economy)
            summary["Run"] = run
            summary["Seed"] = seed
            self.results.append(summary)
            last_economy = economy  # keep the most recent run for optional plots

        self.save_results()
        self.plot_summary()

        if last_economy is None:
            return

        # --- Worker plots (skip gracefully when WFH disabled)
        if self.enable_wfh:
            self.plot_wfh_satisfaction_heatmap(last_economy, save_path=os.path.join(self.output_dir, "satisfaction_heatmap.png"))
            self.plot_worker_wfh_satisfaction_distribution(last_economy, save_path=os.path.join(self.output_dir, "satisfaction_distribution.png"))
            self.plot_wfh_satisfaction_by_firm_size(last_economy, save_path=os.path.join(self.output_dir, "satisfaction_by_firm_size.png"))
            self.plot_wfh_satisfaction_by_experience(last_economy, save_path=os.path.join(self.output_dir, "satisfaction_by_experience.png"))
        else:
            print("WFH disabled: skipping worker WFH satisfaction plots.")

        # --- Firm plots (skip gracefully when WFH disabled)
        if self.enable_wfh:
            self.plot_firm_wfh_volatility(last_economy, save_path=os.path.join(self.output_dir, "firm_wfh_volatility.png"))
            self.plot_strategy_distribution_by_firm_size(last_economy, save_path=os.path.join(self.output_dir, "strategy_distribution.png"))
            self.plot_hiring_success_vs_wfh(last_economy, save_path=os.path.join(self.output_dir, "hiring_success_vs_wfh.png"))
            self.plot_firm_preferred_wfh_strategy(last_economy, save_path=os.path.join(self.output_dir, "preferred_wfh_strategy.png"))
        else:
            print("WFH disabled: skipping firm WFH strategy plots.")

        self.compute_coefficient_of_variation()

    def extract_metrics(self, economy):
        # Unemployment rate
        unemployed = len(economy.unemployed_workers)
        employed = sum(len(f.workers) for f in economy.firms)
        total_workers = unemployed + employed
        unemployment_rate = unemployed / total_workers if total_workers > 0 else 0

        if not self.enable_wfh:
            # Neutralized WFH metrics to keep schema without affecting results
            avg_wage_multiplier = np.mean([f.wage_multiplier for f in economy.firms]) if economy.firms else 0.0
            all_workers = [w for f in economy.firms for w in f.workers] + economy.unemployed_workers
            avg_worker_utility = np.mean([w.utility for w in all_workers]) if all_workers else 0.0
            adoption_rate = {f"WFH_{size}_rate": 0.0 for size in ["Micro", "Small", "Medium", "Large"]}

            return {
                "UnemploymentRate": unemployment_rate,
                "TotalWFHOffers": 0,
                "TotalFirmsOfferingWFH": 0,
                "AvgFirmWFH": 0.0,
                "AvgWageMultiplier": avg_wage_multiplier,
                "AvgWorkerUtility": avg_worker_utility,
                "AvgWFHSatisfaction": 1.0,  # defined as perfect match when WFH is off
                **adoption_rate
            }

        # --- WFH-enabled path ---
        wfh_offers = [firm.WFH_offer for firm in economy.firms]
        wfh_offer_counts = Counter(wfh_offers)
        total_wfh_offers = sum(wfh_offer_counts.values())

        firm_wfh_distribution = defaultdict(Counter)
        for firm in economy.firms:
            if firm.name.startswith("MI"):
                size = "Micro"
            elif firm.name.startswith("S"):
                size = "Small"
            elif firm.name.startswith("M"):
                size = "Medium"
            elif firm.name.startswith("L"):
                size = "Large"
            else:
                continue
            firm_wfh_distribution[size][firm.WFH_offer] += 1

        total_firms_offering_wfh = sum(sum(c.values()) for c in firm_wfh_distribution.values())

        avg_wage_multiplier = np.mean([f.wage_multiplier for f in economy.firms]) if economy.firms else 0.0
        avg_firm_wfh = np.mean([f.WFH_offer for f in economy.firms]) if economy.firms else 0.0

        # Average worker utility
        all_workers = [w for f in economy.firms for w in f.workers] + economy.unemployed_workers
        avg_worker_utility = np.mean([w.utility for w in all_workers]) if all_workers else 0.0

        # Worker WFH preference satisfaction
        satisfied = [
            abs(w.WFH_preference - f.WFH_offer)
            for f in economy.firms
            for w in f.workers
        ]
        avg_worker_satisfaction = 1 - np.mean(satisfied) if satisfied else 1.0

        # WFH adoption by firm size
        wfh_adoption_by_size = {"Micro": 0, "Small": 0, "Medium": 0, "Large": 0}
        size_counts = {"Micro": 0, "Small": 0, "Medium": 0, "Large": 0}
        for f in economy.firms:
            if f.name.startswith("MI"):
                size = "Micro"
            elif f.name.startswith("S"):
                size = "Small"
            elif f.name.startswith("M"):
                size = "Medium"
            elif f.name.startswith("L"):
                size = "Large"
            else:
                continue
            size_counts[size] += 1
            if f.WFH_offer > 0:
                wfh_adoption_by_size[size] += 1

        adoption_rate = {
            f"WFH_{size}_rate": (wfh_adoption_by_size[size] / size_counts[size]) if size_counts[size] > 0 else 0.0
            for size in wfh_adoption_by_size
        }

        return {
            "UnemploymentRate": unemployment_rate,
            "TotalWFHOffers": total_wfh_offers,
            "TotalFirmsOfferingWFH": total_firms_offering_wfh,
            "AvgFirmWFH": avg_firm_wfh,
            "AvgWageMultiplier": avg_wage_multiplier,
            "AvgWorkerUtility": avg_worker_utility,
            "AvgWFHSatisfaction": avg_worker_satisfaction,
            **adoption_rate
        }

    def save_results(self):
        df = pd.DataFrame(self.results)
        csv_path = os.path.join(self.output_dir, "monte_carlo_results.csv")
        df.to_csv(csv_path, index=False)

        seeds_path = os.path.join(self.output_dir, "seeds_used.txt")
        with open(seeds_path, "w") as f:
            for seed in self.used_seeds:
                f.write(f"{seed}\n")

        print(f"Saved Monte Carlo results to {csv_path}")
        print(f"Saved seeds list to {seeds_path}")

    def plot_summary(self):
        df = pd.DataFrame(self.results)
        if df.empty:
            print("No results to plot.")
            return

        # (col, title)
        metrics = [
            ("UnemploymentRate", "Unemployment Rate"),
            ("TotalWFHOffers", "Total WFH Offers"),
            ("TotalFirmsOfferingWFH", "Total Firms Offering WFH"),
            ("WFH_Micro_rate", "Micro Firm WFH Rate"),
            ("WFH_Small_rate", "Small Firm WFH Rate"),
            ("WFH_Medium_rate", "Medium Firm WFH Rate"),
            ("WFH_Large_rate", "Large Firm WFH Rate"),
            ("AvgWorkerUtility", "Average Worker Utility"),
            ("AvgWFHSatisfaction", "Avg Worker WFH Satisfaction"),
            ("AvgWageMultiplier", "Average Wage Multiplier"),
        ]

        present = [(c, t) for c, t in metrics if c in df.columns]
        n = len(present)
        if n == 0:
            print("No plottable metrics found in results.")
            return

        cols = 3
        rows = math.ceil(n / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.5 * rows))
        if rows == 1 and cols == 1:
            axes = [axes]
        else:
            axes = axes.flatten()

        for ax, (col, title) in zip(axes, present):
            df[col].plot(kind="hist", bins=10, grid=True, ax=ax, title=title)
            mean_val = df[col].mean()
            ax.axvline(mean_val, color='red', linestyle='dashed', linewidth=1)
            ymax = ax.get_ylim()[1]
            ax.text(mean_val, ymax * 0.9, f"Mean: {mean_val:.3f}", color='red', fontsize=9, ha='center')
            ax.set_xlabel("Value")
            ax.set_ylabel("Frequency")

        # Hide any unused axes
        for ax in axes[len(present):]:
            ax.set_visible(False)

        fig.suptitle("Monte Carlo Simulation Summary" + ("" if self.enable_wfh else " (WFH disabled)"), fontsize=16)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])

        output_path = os.path.join(self.output_dir, "monte_carlo_summary_plots.png")
        plt.savefig(output_path)
        print(f"Monte Carlo summary plot saved to {output_path}")
        plt.close()

    def compute_coefficient_of_variation(self):
        """
        Computes the Coefficient of Variation (CV = std / mean)
        for each main metric across Monte Carlo runs.
        """
        df = pd.DataFrame(self.results)
        metrics = ["UnemploymentRate", "AvgFirmWFH", "AvgWFHSatisfaction", "AvgWageMultiplier"]

        cv_results = {}
        for metric in metrics:
            if metric not in df.columns or df[metric].empty:
                cv_results[metric] = None
                continue
            mean = df[metric].mean()
            std = df[metric].std()
            if mean != 0:
                cv_results[metric] = round(std / mean, 4)
            else:
                cv_results[metric] = None  # Avoid division by zero

        print("\n📊 Coefficient of Variation (CV) Summary:")
        for metric, value in cv_results.items():
            if value is not None:
                print(f" - {metric}: CV = {value:.4f}")
            else:
                print(f" - {metric}: CV = undefined (mean is zero)")

        return cv_results

    # ====== WFH-sensitive plots (skip when WFH disabled) ======

    def plot_worker_wfh_satisfaction_distribution(self, economy, save_path=None):
        """Distribution of individual WFH satisfaction across employed workers."""
        if not self.enable_wfh:
            print("WFH disabled: skipping plot_worker_wfh_satisfaction_distribution.")
            return

        satisfaction_scores = [
            1 - abs(w.WFH_preference - f.WFH_offer)
            for f in economy.firms
            for w in f.workers
        ]

        if not satisfaction_scores:
            print("No employed workers found. Cannot plot satisfaction distribution.")
            return

        plt.figure(figsize=(10, 5))
        plt.hist(satisfaction_scores, bins=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0], edgecolor='black', alpha=0.7)
        plt.axvline(np.mean(satisfaction_scores), color='red', linestyle='--', label=f"Mean: {np.mean(satisfaction_scores):.2f}")
        plt.title("Distribution of Worker WFH Satisfaction Scores")
        plt.xlabel("Satisfaction Score (1 = Perfect Match)")
        plt.ylabel("Number of Workers")
        plt.grid(True)
        plt.legend()

        if save_path:
            plt.savefig(save_path)
            print(f"Satisfaction distribution plot saved to {save_path}")
            plt.close()
        else:
            plt.show()

    def plot_wfh_satisfaction_by_experience(self, economy, save_path=None):
        """WFH satisfaction grouped by experience level."""
        if not self.enable_wfh:
            print("WFH disabled: skipping plot_wfh_satisfaction_by_experience.")
            return

        levels = {"Junior": [], "Mid": [], "Senior": []}
        for firm in economy.firms:
            for worker in firm.workers:
                score = 1 - abs(worker.WFH_preference - firm.WFH_offer)
                if worker.experience <= 2:
                    levels["Junior"].append(score)
                elif 2 < worker.experience <= 5:
                    levels["Mid"].append(score)
                else:
                    levels["Senior"].append(score)

        fig, ax = plt.subplots(figsize=(10, 6))
        bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        for level, scores in levels.items():
            if scores:
                ax.hist(scores, bins=bins, alpha=0.6, label=level, edgecolor='black')
        ax.set_title("WFH Satisfaction Distribution by Experience Level")
        ax.set_xlabel("Satisfaction Score (1 = Perfect Match)")
        ax.set_ylabel("Number of Workers")
        ax.legend()
        ax.grid(True)

        if save_path:
            plt.savefig(save_path)
            plt.close()
            print(f"Satisfaction plot saved to {save_path}")
        else:
            plt.show()

    def plot_wfh_satisfaction_by_firm_size(self, economy, save_path=None):
        """WFH satisfaction grouped by firm size."""
        if not self.enable_wfh:
            print("WFH disabled: skipping plot_wfh_satisfaction_by_firm_size.")
            return

        size_groups = {"Micro": [], "Small": [], "Medium": [], "Large": []}
        for firm in economy.firms:
            if firm.name.startswith("MI"):
                size = "Micro"
            elif firm.name.startswith("S"):
                size = "Small"
            elif firm.name.startswith("M"):
                size = "Medium"
            elif firm.name == "L1":
                size = "Large"
            else:
                continue
            for worker in firm.workers:
                score = 1 - abs(worker.WFH_preference - firm.WFH_offer)
                size_groups[size].append(score)

        fig, ax = plt.subplots(figsize=(10, 6))
        bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        for size, scores in size_groups.items():
            if scores:
                ax.hist(scores, bins=bins, alpha=0.6, label=f"{size} Firms", edgecolor='black')

        ax.set_title("WFH Satisfaction Distribution by Firm Size")
        ax.set_xlabel("Satisfaction Score (1 = Perfect Match)")
        ax.set_ylabel("Number of Workers")
        ax.legend()
        ax.grid(True)

        if save_path:
            plt.savefig(save_path)
            plt.close()
            print(f"Satisfaction plot saved to {save_path}")
        else:
            plt.show()

    def plot_wfh_satisfaction_heatmap(self, economy, save_path=None):
        """2D heatmap of average WFH satisfaction by experience and firm size."""
        if not self.enable_wfh:
            print("WFH disabled: skipping plot_wfh_satisfaction_heatmap.")
            return

        data = {
            "Junior": {"Micro": [], "Small": [], "Medium": [], "Large": []},
            "Mid":    {"Micro": [], "Small": [], "Medium": [], "Large": []},
            "Senior": {"Micro": [], "Small": [], "Medium": [], "Large": []}
        }

        for firm in economy.firms:
            if firm.name.startswith("MI"):
                size = "Micro"
            elif firm.name.startswith("S"):
                size = "Small"
            elif firm.name.startswith("M"):
                size = "Medium"
            elif firm.name == "L1":
                size = "Large"
            else:
                continue

            for worker in firm.workers:
                score = 1 - abs(worker.WFH_preference - firm.WFH_offer)
                if worker.experience <= 2:
                    level = "Junior"
                elif 2 < worker.experience <= 5:
                    level = "Mid"
                else:
                    level = "Senior"
                data[level][size].append(score)

        heatmap_data = {
            level: [np.mean(data[level][size]) if data[level][size] else 0 for size in ["Micro", "Small", "Medium", "Large"]]
            for level in ["Junior", "Mid", "Senior"]
        }
        df = pd.DataFrame(heatmap_data, index=["Micro", "Small", "Medium", "Large"]).T

        plt.figure(figsize=(8, 6))
        sns.heatmap(df, annot=True, cmap="YlGnBu", fmt=".2f", cbar_kws={'label': 'Avg Satisfaction'})
        plt.title("Average WFH Satisfaction by Experience and Firm Size")
        plt.xlabel("Firm Size")
        plt.ylabel("Experience Level")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path)
            plt.close()
            print(f"WFH satisfaction heatmap saved to {save_path}")
        else:
            plt.show()

    def plot_hiring_success_vs_wfh(self, economy, save_path=None):
        """Heatmap: avg positions filled by WFH offer and firm size."""
        if not self.enable_wfh:
            print("WFH disabled: skipping plot_hiring_success_vs_wfh.")
            return

        data = defaultdict(lambda: defaultdict(list))
        WFH_levels = [0.0, 0.35, 0.75, 1.0]

        for firm in economy.firms:
            if firm.name.startswith("MI"):
                size = "Micro"
            elif firm.name.startswith("S"):
                size = "Small"
            elif firm.name.startswith("M"):
                size = "Medium"
            elif firm.name.startswith("L"):
                size = "Large"
            else:
                continue

            if hasattr(firm, 'wfh_hiring_log'):
                for wfh_level, filled_list in firm.wfh_hiring_log.items():
                    wfh_bucket = min(WFH_levels, key=lambda x: abs(x - wfh_level))
                    data[wfh_bucket][size].extend(filled_list)

        df = pd.DataFrame({
            wfh: {size: np.mean(data[wfh][size]) if data[wfh][size] else 0 for size in ['Micro', 'Small', 'Medium', 'Large']}
            for wfh in WFH_levels
        }).T

        plt.figure(figsize=(8, 6))
        sns.heatmap(df, annot=True, cmap="YlGnBu", fmt=".1f", cbar_kws={'label': 'Avg Positions Filled'})
        plt.title("Hiring Success by Firm WFH Offer and Size")
        plt.xlabel("Firm Size")
        plt.ylabel("WFH Offer Level")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path)
            plt.close()
            print(f"Hiring heatmap saved to {save_path}")
        else:
            plt.show()

    def plot_firm_wfh_volatility(self, economy, save_path=None):
        """Average number of WFH offer changes per firm, by size."""
        if not self.enable_wfh:
            print("WFH disabled: skipping plot_firm_wfh_volatility.")
            return

        volatility_by_size = defaultdict(list)
        for firm in economy.firms:
            if not hasattr(firm, "WFH_history"):
                continue

            if firm.name.startswith("MI"):
                size = "Micro"
            elif firm.name.startswith("S"):
                size = "Small"
            elif firm.name.startswith("M"):
                size = "Medium"
            elif firm.name.startswith("L"):
                size = "Large"
            else:
                continue

            history = getattr(firm, "WFH_history", [])
            changes = sum(1 for i in range(1, len(history)) if history[i] != history[i-1])
            volatility_by_size[size].append(changes)

        sizes = ['Micro', 'Small', 'Medium', 'Large']
        avg_changes = [np.mean(volatility_by_size[s]) if volatility_by_size[s] else 0 for s in sizes]

        plt.figure(figsize=(8, 5))
        bars = plt.bar(sizes, avg_changes, color='salmon', edgecolor='black')
        plt.axhline(0, color='black', linewidth=0.8)
        plt.title("Average Number of WFH Offer Changes by Firm Size")
        plt.ylabel("WFH Strategy Volatility")
        plt.xlabel("Firm Size")
        for bar, val in zip(bars, avg_changes):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{val:.2f}", ha='center', va='bottom')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path)
            plt.close()
            print(f"WFH volatility plot saved to {save_path}")
        else:
            plt.show()

    def plot_firm_preferred_wfh_strategy(self, economy, save_path=None):
        """Average WFH offer under the firm's preferred WFH strategy, by size."""
        if not self.enable_wfh:
            print("WFH disabled: skipping plot_firm_preferred_wfh_strategy.")
            return

        firm_sizes = {"Micro": [], "Small": [], "Medium": [], "Large": []}
        wfh_strategies = {"strategy_2", "lower_WFH"}

        for firm in economy.firms:
            if firm.name.startswith("MI"):
                size = "Micro"
            elif firm.name.startswith("S"):
                size = "Small"
            elif firm.name.startswith("M"):
                size = "Medium"
            elif firm.name.startswith("L"):
                size = "Large"
            else:
                continue

            preferred = firm.learning_memory.get("preferred_strategy")
            if preferred in wfh_strategies:
                firm_sizes[size].append(firm.WFH_offer)

        size_labels = ["Micro", "Small", "Medium", "Large"]
        avg_best_wfh = [np.mean(firm_sizes[size]) if firm_sizes[size] else 0 for size in size_labels]

        plt.figure(figsize=(8, 5))
        bars = plt.bar(size_labels, avg_best_wfh, color='mediumorchid', edgecolor='black')
        plt.ylim(0, 1.1)
        plt.title("Average WFH Offer of Preferred WFH Strategy by Firm Size")
        plt.ylabel("WFH Offer")
        plt.xlabel("Firm Size")
        for bar, val in zip(bars, avg_best_wfh):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{val:.2f}", ha='center', va='bottom')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path)
            plt.close()
            print(f"Preferred WFH strategy plot saved to {save_path}")
        else:
            plt.show()


def _run_normal(cycles: int, seed: int | None):
    """Run a single simulation headlessly."""
    print(f"🟢 Starting single run with cycles={cycles}" + (f", seed={seed}" if seed is not None else ""))
    economy = Economy(cycles=cycles, total_cycles=cycles, seed=seed, gui=None, run_number=None)
    economy.headless = True  # ensure no GUI/plots

    economy.create_micro_firms()
    economy.create_small_firms()
    economy.create_medium_firms()
    economy.create_large_firm()
    economy.create_unemployed_force()

    economy.run_simulation()
    print("✅ Single run completed.")


def main():
    parser = argparse.ArgumentParser(
        description="Run the labor market simulation either once (--normal) or as Monte Carlo (--montecarlo)."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--normal", action="store_true", help="Run a single simulation")
    mode.add_argument("--montecarlo", action="store_true", help="Run multiple simulations")

    parser.add_argument("--cycles", type=int, required=True, help="Number of cycles to run")
    parser.add_argument("--runs", type=int, default=2, help="Number of Monte Carlo runs (only for --montecarlo)")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed for --normal mode")
    parser.add_argument("--outdir", type=str, default="mc_output", help="Output directory for Monte Carlo results")

    args = parser.parse_args()

    if args.normal:
        _run_same_warning = []  # placeholder if you want to warn on ignored flags later
        _run_normal(cycles=args.cycles, seed=args.seed)
    else:
        runner = MonteCarloRunner(num_simulations=args.runs, cycles=args.cycles, output_dir=args.outdir)
        runner.run_simulations()
        print(f"✅ Monte Carlo completed. Results in: {args.outdir}")


if __name__ == "__main__":
    main()
