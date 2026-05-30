import os
import math
import random
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# Make mplcursors optional (nice tooltips if available)
try:
    import mplcursors
except Exception:
    mplcursors = None


class Statistics:
    def __init__(self, economy):
        # --- read global WFH switch
        try:
            from config import ENABLE_WFH as CFG_WFH
            self.enable_wfh = bool(CFG_WFH)
        except Exception:
            self.enable_wfh = False

        self.economy = economy
        self.unemployment_by_cycle = {}
        # Headless mode (batch/CI): figures are saved to disk instead of shown
        self._headless = bool(getattr(economy, 'headless', False))

    # ---------- Employment / Unemployment ----------

    def calculate_total_employed(self):
        """Total employed workers across all firms."""
        return sum(len(firm.workers) for firm in self.economy.firms)

    def print_unemployment_rate(self, cycle):
        total_unemployed = len(self.economy.unemployed_workers)
        print(f"Unemployment rate in cycle {cycle} was {total_unemployed}")

    def track_unemployment_rate(self, cycle):
        """Compute unemployment share and store it by cycle."""
        total_employed = self.calculate_total_employed()
        total_unemployed = len(self.economy.unemployed_workers)
        labor_force = total_employed + total_unemployed
        unemployment_rate = (total_unemployed / labor_force) if labor_force > 0 else 0.0
        self.unemployment_by_cycle[cycle] = unemployment_rate

    def plot_unemployment_rate(self):
        """Show (or save) unemployment rate over cycles."""
        if not self.unemployment_by_cycle:
            print("No unemployment data to plot.")
            return

        cycles = sorted(self.unemployment_by_cycle.keys())
        rates = [self.unemployment_by_cycle[c] for c in cycles]

        fig, ax = plt.subplots(figsize=(10, 6))
        line, = ax.plot(cycles, rates, marker='o', label='Unemployment Rate')

        if mplcursors is not None:
            cursor = mplcursors.cursor(line, hover=True)
            cursor.connect(
                "add",
                lambda sel: sel.annotation.set_text(
                    f"Cycle {int(sel.index)+1}:\n{rates[int(sel.index)] * 100:.1f}% unemployed"
                ),
            )

        ax.set_title("Unemployment Rate Over Cycles")
        ax.set_xlabel("Cycle")
        ax.set_ylabel("Unemployment Rate")
        ax.grid(True)
        ax.legend()
        ax.set_xticks(cycles)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x)}"))

        if self._headless:
            out = os.path.join(os.getcwd(), "output")
            os.makedirs(out, exist_ok=True)
            path = os.path.join(out, "unemployment_rate.png")
            plt.savefig(path)
            plt.close(fig)
            print(f"Unemployment rate plot saved to {path}")
        else:
            plt.show()

    # ---------- Firm lookups ----------

    def find_firm(self, firm_id):
        """
        Find a firm by its ID and print details.
        Returns a dict with summary if found, else None.
        """
        firm = next((f for f in self.economy.firms if f.id == firm_id), None)
        if not firm:
            print(f"Firm with ID {firm_id} not found.")
            return None

        print(f"\n=== Firm {firm.id} Details ===")
        print(f"Name: {firm.name}")
        print(f"Total Workers: {len(firm.workers)}")
        print(f"Total Hiring Failures: {firm.hiring_failures}")
        print(f"Current Wage Multiplier: {firm.wage_multiplier:.2f}")
        print(f"WFH Offer Intensity: {firm.WFH_offer:.2f}")

        if firm.workers:
            print("\n--- Worker Details ---")
            for w in firm.workers:
                print(
                    f"ID: {w.id}, Age: {w.age}, Experience: {w.experience}, "
                    f"Current Wage: £{w.current_wage}, Utility: {w.utility:.2f}, "
                    f"Employed: {w.is_employed}, WFH Preference: {w.WFH_preference}"
                )
        else:
            print("\n(No workers currently employed at this firm.)")

        return {
            "Firm ID": firm.id,
            "Name": firm.name,
            "Total Workers": len(firm.workers),
            "Hiring Failures": firm.hiring_failures,
            "Wage Multiplier": firm.wage_multiplier,
            "WFH Offer Intensity": firm.WFH_offer,
        }

    # ---------- Final strategy visuals ----------

    def generate_final_strategy_plot(self, strategy_summary):
        """
        Single scatter: final wage multipliers vs. WFH offers, grouped by firm size.
        When WFH is disabled, Y values are all 0.0 (schema preserved).
        """
        color_map = {
            'micro': 'blue',
            'small': 'green',
            'medium': 'orange',
            'large': 'red'
        }

        fig, ax = plt.subplots(figsize=(10, 6))
        for size, firms in strategy_summary.items():
            x = [f['final_wage_multiplier'] for f in firms]
            y = [f['final_WFH_offer'] for f in firms] if self.enable_wfh else [0.0 for _ in firms]
            ax.scatter(x, y, label=f'{size.title()} Firms', alpha=0.7, color=color_map.get(size, 'black'))

        ax.set_title("Final Firm Strategies: Wage Multiplier vs. WFH Offer" +
                     ("" if self.enable_wfh else " (WFH disabled)"))
        ax.set_xlabel("Final Wage Multiplier")
        ax.set_ylabel("Final WFH Offer")
        ax.grid(True)
        ax.legend()
        plt.tight_layout()

        if self._headless:
            out = os.path.join(os.getcwd(), "output")
            os.makedirs(out, exist_ok=True)
            path = os.path.join(out, "final_strategy_plot.png")
            plt.savefig(path)
            plt.close(fig)
            print(f"Final strategy plot saved to {path}")
            return None
        else:
            plt.show()
            return None  # no GUI embed expected

    def generate_final_strategy_subplots(self, strategy_summary):
        """
        Scatter subplots by firm size. Y-axis (WFH) is forced to 0.0 when WFH is disabled.
        Returns a Figure only if you intend to embed it elsewhere (not needed in CLI),
        otherwise shows/saves and returns None.
        """
        firm_categories = {'micro': [], 'small': [], 'medium': [], 'large': []}

        for firm in self.economy.firms:
            if firm.name.startswith('MI'):
                category = 'micro'
            elif firm.name.startswith('S'):
                category = 'small'
            elif firm.name.startswith('M'):
                category = 'medium'
            elif firm.name.startswith('L'):
                category = 'large'
            else:
                continue
            firm_categories[category].append(firm)

        fig, axes = plt.subplots(1, 4, figsize=(20, 5), sharey=True)
        fig.suptitle('Final Firm Strategies by Size\n(Wage Multiplier vs. WFH Offer' +
                     ('' if self.enable_wfh else ' — WFH disabled') + ')', fontsize=16)

        size_labels = ['Micro', 'Small', 'Medium', 'Large']
        category_keys = ['micro', 'small', 'medium', 'large']
        colors = ['blue', 'green', 'orange', 'red']

        for ax, label, key, color in zip(axes, size_labels, category_keys, colors):
            firms = firm_categories[key]
            if not firms:
                ax.set_title(f"{label} Firms")
                ax.set_xlabel("Final Wage Multiplier")
                if ax is axes[0]:
                    ax.set_ylabel("Final WFH Offer")
                ax.grid(True)
                continue

            wage_multipliers = np.array([f.wage_multiplier for f in firms])
            wfh_offers = np.array([f.WFH_offer for f in firms]) if self.enable_wfh else np.zeros(len(firms))

            # small jitter for aesthetics
            jitter_x = wage_multipliers + np.random.normal(0, 0.01, size=len(firms))
            jitter_y = wfh_offers + (np.random.normal(0, 0.01, size=len(firms)) if self.enable_wfh else 0.0)

            scatter = ax.scatter(jitter_x, jitter_y, color=color, label=f"{label} Firms", alpha=0.7)

            if mplcursors is not None:
                labels = [f"{f.name}\nWage x{f.wage_multiplier:.2f}\nWFH {(f.WFH_offer if self.enable_wfh else 0.0):.2f}"
                          for f in firms]
                cur = mplcursors.cursor(scatter, hover=True)
                cur.connect("add", lambda sel, labels=labels: sel.annotation.set_text(labels[sel.index]))

            ax.set_title(f"{label} Firms")
            ax.set_xlabel("Final Wage Multiplier")
            ax.grid(True)
            if ax is axes[0]:
                ax.set_ylabel("Final WFH Offer")

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])

        if self._headless:
            out = os.path.join(os.getcwd(), "output")
            os.makedirs(out, exist_ok=True)
            path = os.path.join(out, "final_strategy_subplots.png")
            plt.savefig(path)
            plt.close(fig)
            print(f"Final strategy subplots saved to {path}")
            return None
        else:
            plt.show()
            return None  # no GUI embed expected

    def generate_strategy_summary_table(self, strategy_summary):
        """
        Build summary rows (averages by firm size). WFH columns are 0.0 when disabled.
        Returns (list_of_rows, pandas.DataFrame)
        """
        summary_data = []

        for size, firms in strategy_summary.items():
            if firms:
                avg_final_wage = sum(f['final_wage_multiplier'] for f in firms) / len(firms)
                avg_initial_wage = sum(f['initial_wage_multiplier'] for f in firms) / len(firms)

                if self.enable_wfh:
                    avg_final_wfh = sum(f['final_WFH_offer'] for f in firms) / len(firms)
                    avg_initial_wfh = sum(f['initial_WFH_offer'] for f in firms) / len(firms)
                else:
                    avg_final_wfh = 0.0
                    avg_initial_wfh = 0.0

                count = len(firms)
            else:
                avg_initial_wage = avg_final_wage = 0
                avg_initial_wfh = avg_final_wfh = 0
                count = 0

            summary_data.append({
                "Firm Size": size.capitalize(),
                "Number of Firms": count,
                "Initial Avg Wage Multiplier": round(avg_initial_wage, 2),
                "Final Avg Wage Multiplier": round(avg_final_wage, 2),
                "Initial Avg WFH Offer": round(avg_initial_wfh, 2),
                "Final Avg WFH Offer": round(avg_final_wfh, 2)
            })

        # Log to file
        self.economy.logger.info("\n=== Strategy Evolution Summary by Firm Size ===")
        for row in summary_data:
            self.economy.logger.info(
                f"{row['Firm Size']}: Count={row['Number of Firms']}, "
                f"Start Wage x{row['Initial Avg Wage Multiplier']} → End x{row['Final Avg Wage Multiplier']}, "
                f"Start WFH {row['Initial Avg WFH Offer']} → End {row['Final Avg WFH Offer']}"
            )

        return summary_data, pd.DataFrame(summary_data)

    def plot_strategy_evolution(self, strategy_evolution, total_cycles):
        """
        Plots WFH (kept at 0 when disabled) and wage multiplier evolution by firm size.
        Saves or shows depending on headless flag.
        """
        cycles = list(range(1, total_cycles + 1))

        # ---- Plot 1: WFH Offer Evolution ----
        fig1, ax1 = plt.subplots(figsize=(12, 5))
        lines = []
        labels = []

        for size, data in strategy_evolution.items():
            y = data["WFH_offer"] if self.enable_wfh else [0.0] * len(cycles)
            if len(y) == len(cycles):
                line, = ax1.plot(cycles, y, label=f"{size} Firms")
                lines.append(line)
                labels.append([f"{size} - Cycle {c}: {v:.2f}" for c, v in zip(cycles, y)])
            else:
                print(f"[WARNING] Skipping {size} (WFH) due to length mismatch: {len(cycles)} vs {len(y)}")

        ax1.set_title("WFH Offer Evolution by Firm Size" + ("" if self.enable_wfh else " (WFH disabled)"))
        ax1.set_xlabel("Cycle")
        ax1.set_ylabel("Average WFH Offer")
        ax1.legend()
        ax1.grid(True)
        plt.tight_layout()

        if mplcursors is not None:
            for line, label_set in zip(lines, labels):
                cur = mplcursors.cursor(line, hover=True)
                cur.connect("add", lambda sel, labels=label_set: sel.annotation.set_text(labels[sel.index]))

        # ---- Plot 2: Wage Multiplier Evolution ----
        fig2, ax2 = plt.subplots(figsize=(12, 5))
        for size, data in strategy_evolution.items():
            y = data["wage_multiplier"]
            if len(y) == len(cycles):
                ax2.plot(cycles, y, label=f"{size}")
            else:
                print(f"[WARNING] Skipping {size} (Wage Multiplier) due to length mismatch: {len(cycles)} vs {len(y)}")

        ax2.set_title("Wage Multiplier Evolution by Firm Size")
        ax2.set_xlabel("Cycle")
        ax2.set_ylabel("Average Wage Multiplier")
        ax2.legend()
        ax2.grid(True)
        plt.tight_layout()

        if self._headless:
            out = os.path.join(os.getcwd(), 'output')
            os.makedirs(out, exist_ok=True)
            p1 = os.path.join(out, 'wfh_offer_evolution.png')
            p2 = os.path.join(out, 'wage_multiplier_evolution.png')
            fig1.savefig(p1)
            fig2.savefig(p2)
            plt.close(fig1)
            plt.close(fig2)
            print(f"WFH offer evolution plot saved to {p1}")
            print(f"Wage multiplier evolution plot saved to {p2}")
        else:
            plt.show()

    # ---------- WFH summaries / distributions ----------

    def generate_wfh_preference_summary(self):
        """
        Count final WFH strategies by firm size and worker experience.
        When WFH is disabled, values are 0.0 but schema is preserved.
        """
        # Firms
        firm_wfh_counts = defaultdict(Counter)
        for firm in self.economy.firms:
            if firm.name.startswith("MI"):
                category = "Micro"
            elif firm.name.startswith("S"):
                category = "Small"
            elif firm.name.startswith("M"):
                category = "Medium"
            elif firm.name == "L1":
                category = "Large"
            else:
                continue
            value = firm.WFH_offer if self.enable_wfh else 0.0
            firm_wfh_counts[category][value] += 1

        # Workers
        worker_wfh_counts = {"Junior": Counter(), "Mid": Counter(), "Senior": Counter()}
        all_workers = [w for firm in self.economy.firms for w in firm.workers] + self.economy.unemployed_workers
        for worker in all_workers:
            if worker.experience <= 2:
                level = "Junior"
            elif 2 < worker.experience <= 5:
                level = "Mid"
            else:
                level = "Senior"
            value = worker.WFH_preference if self.enable_wfh else 0.0
            worker_wfh_counts[level][value] += 1

        # Log
        self.economy.logger.info("\n=== Final WFH Preference Summary ===")
        self.economy.logger.info("\n--- Firms by Size ---")
        for size, counts in firm_wfh_counts.items():
            self.economy.logger.info(f"{size}: {dict(counts)}")
        self.economy.logger.info("\n--- Workers by Experience ---")
        for level, counts in worker_wfh_counts.items():
            self.economy.logger.info(f"{level}: {dict(counts)}")

        return firm_wfh_counts, worker_wfh_counts

    def compute_WFH_strategy_distribution(self):
        """
        Collect the WFH strategy preference distribution for both firms and workers.
        Values are coerced to 0.0 when WFH is disabled.
        """
        firm_distribution = {'Micro': [], 'Small': [], 'Medium': [], 'Large': []}
        for firm in self.economy.firms:
            if firm.name.startswith('MI'):
                firm_distribution['Micro'].append(firm.WFH_offer if self.enable_wfh else 0.0)
            elif firm.name.startswith('S'):
                firm_distribution['Small'].append(firm.WFH_offer if self.enable_wfh else 0.0)
            elif firm.name.startswith('M'):
                firm_distribution['Medium'].append(firm.WFH_offer if self.enable_wfh else 0.0)
            elif firm.name == 'L1':
                firm_distribution['Large'].append(firm.WFH_offer if self.enable_wfh else 0.0)

        firm_counts = {size: dict(Counter(values)) for size, values in firm_distribution.items()}

        worker_distribution = {'Junior': [], 'Mid': [], 'Experienced': []}
        all_workers = [w for f in self.economy.firms for w in f.workers] + self.economy.unemployed_workers
        for worker in all_workers:
            if worker.experience < 3:
                group = 'Junior'
            elif 3 <= worker.experience < 7:
                group = 'Mid'
            else:
                group = 'Experienced'
            worker_distribution[group].append(worker.WFH_preference if self.enable_wfh else 0.0)

        worker_counts = {level: dict(Counter(values)) for level, values in worker_distribution.items()}
        return firm_counts, worker_counts
