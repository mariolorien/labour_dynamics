import numpy as np
import pandas as pd
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from economyslr import Economy
import seaborn as sns
from collections import defaultdict, Counter
from simulation_statisticsslr import StatisticsSLR  

class MonteCarloRunner:
    def __init__(self, num_simulations=2, cycles=2, gui_reference = None, headless = True, cycle_seeds = None, output_dir="mc_output"):
        self.num_simulations = num_simulations
        self.cycles = cycles
        self.gui_reference = gui_reference
        self.headless = headless
        self.cycle_seeds = cycle_seeds or []
        self.output_dir = output_dir

        # These will be set per run in run_simulations()
        self.economy = None        
        self.stats = None         
        self.used_seeds = []      
        self.results = [] 
        os.makedirs(self.output_dir, exist_ok=True)

    def run_simulations(self):
        for run in range(1, self.num_simulations + 1):
            if self.cycle_seeds and len(self.cycle_seeds) >= run:
                 seed = self.cycle_seeds[run - 1]
            else:
                 seed = np.random.randint(1, 1_000_000)


            self.used_seeds.append(seed)
            print(f"\n🟢 Starting Monte Carlo Run {run}/{self.num_simulations} with seed {seed}")
            print(f"Starting Sensitivity Analysis: Maximum Number of Applications is 300 (Base is 120)")
            print(f"Method (self.max_application on the constructor)")

            economy = Economy(cycles=self.cycles, total_cycles=self.cycles, seed=seed, gui=None, run_number=run)
            economy.headless = True  # Suppress GUI/plots

            self.economy = economy 
            self.stats = StatisticsSLR(economy)

            economy.create_micro_firms()
            economy.create_small_firms()
            economy.create_medium_firms()
            economy.create_large_firm()
            economy.create_unemployed_force()

            economy.run_simulation()
            summary = self.extract_metrics(economy)
            summary["Run"] = run    
            summary["Seed"] = seed
            self.results.append(summary)

        self.save_results()
        self.plot_summary()
        # Workers plotting 
        self.plot_worker_wfh_satisfaction_distribution(economy)
        self.plot_wfh_satisfaction_by_experience(economy)
        self.plot_worker_wfh_satisfaction_distribution(economy, save_path=os.path.join(self.output_dir, "satisfaction_distribution.png"))
        
        self.plot_wfh_satisfaction_by_experience(economy, save_path=os.path.join(self.output_dir, "satisfaction_by_experience.png"))

        # Firms plotting 
        self.plot_firm_wfh_volatility(economy, save_path=os.path.join(self.output_dir, "firm_wfh_volatility.png")) 
        self.plot_wfh_satisfaction_by_firm_size(economy, save_path=os.path.join(self.output_dir, "satisfaction_by_firm_size.png")) #yes 
        # self.plot_strategy_distribution_by_firm_size(economy, save_path=os.path.join(self.output_dir, "strategy_distribution.png"))
        self.compute_coefficient_of_variation()



    def extract_metrics(self, economy):
        # Unemployment rate
        unemployed = len(economy.unemployed_workers)
        employed = sum(len(f.workers) for f in economy.firms)
        total_workers = unemployed + employed
        unemployment_rate = unemployed / total_workers if total_workers > 0 else 0

        # Count occurrences of each WFH offer level
        wfh_offers = [firm.WFH_offer for firm in economy.firms]
        wfh_offer_counts = Counter(wfh_offers)
        total_wfh_offers = sum(wfh_offer_counts.values())

        # Count WFH offer divided by firm size 
        firm_wfh_distribution = defaultdict(Counter)

        for firm in economy.firms:
            if firm.name.startswith("MI"):
               size = "Micro"
            elif firm.name.startswith("S"):
               size = "Small"
            elif firm.name.startswith("M"):
                size = "Medium" 
            elif firm.name.startswith("L1"):
                size = "Large"
            else: 
                continue 

            firm_wfh_distribution[size][firm.WFH_offer] += 1

        total_firms_offering_wfh = sum(
             sum(counter.values()) for counter in firm_wfh_distribution.values()
        )

        # Average wage multiplier amongst firms 
        avg_wage_multiplier = np.mean([f.wage_multiplier for f in economy.firms])
        avg_firm_wfh = np.mean([f.WFH_offer for f in economy.firms]) if economy.firms else 0

         # Average worker utility
        all_workers = [w for f in economy.firms for w in f.workers] + economy.unemployed_workers
        avg_worker_utility = np.mean([w.utility for w in all_workers]) if all_workers else 0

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
            elif f.name == "L1":
                size = "Large"
            else:
               continue

            size_counts[size] += 1
            if f.WFH_offer > 0:
                 wfh_adoption_by_size[size] += 1

        adoption_rate = {
            f"WFH_{size}_rate": wfh_adoption_by_size[size] / size_counts[size] if size_counts[size] > 0 else 0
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

    def plot_summary(self):
        df = pd.DataFrame(self.results)

        fig, axes = plt.subplots(3, 2, figsize=(12, 8))
        axes = axes.flatten()

        metrics = [
            ("WFH_Micro_rate", "Micro Firm WFH Rate"),
            ("WFH_Small_rate", "Small Firm WFH Rate"),
            ("WFH_Medium_rate", "Medium Firm WFH Rate"),
            ("AvgWorkerUtility", "Average Worker Utility"),
            ("AvgWFHSatisfaction", "Avg Worker WFH Satisfaction"),
            ("AvgWageMultiplier", "Average Wage Multiplier"),
        ]

        
        for ax, (col, title) in zip(axes, metrics):
            df[col].plot(kind="hist", bins=10, grid=True, ax=ax, title=title)

             # Draw mean line
            mean_val = df[col].mean()
            ax.axvline(mean_val, color='red', linestyle='dashed', linewidth=1)
            ax.text(mean_val, ax.get_ylim()[1]*0.9, f"Mean: {mean_val:.3f}",
                   color='red', fontsize=9, ha='center')
            ax.set_xlabel("Value")
            ax.set_ylabel("Frequency")

        fig.suptitle("Monte Carlo Simulation Summary", fontsize=16)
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
            mean = df[metric].mean()
            std = df[metric].std()
            if mean != 0:
               cv = std / mean
               cv_results[metric] = round(cv, 4)
            else:
               cv_results[metric] = None  # Avoid division by zero

        print("\n📊 Coefficient of Variation (CV) Summary:")
        for metric, value in cv_results.items():
            if value is not None:
                print(f" - {metric}: CV = {value:.4f}")
            else:
                print(f" - {metric}: CV = undefined (mean is zero)")

        return cv_results

    import matplotlib.pyplot as plt

    def plot_worker_wfh_satisfaction_distribution(self, economy, save_path=None):
        """
        Plots the distribution of individual WFH satisfaction scores across all employed workers.
        Satisfaction = 1 - abs(WFH_preference - WFH_offer)
        """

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
        # Annotate each bar with its count
        ax = plt.gca()
        for patch in ax.patches:
            height = patch.get_height()
            if height > 0:
                x = patch.get_x() + patch.get_width() / 2
                ax.text(
                    x,
                    height + ax.get_ylim()[1] * 0.01,
                    f"{int(height)}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    color="black"
                 )

        plt.title("Distribution of Worker WFH Satisfaction Scores")
        plt.xlabel("Satisfaction Score (1 = Perfect Match)")
        plt.ylabel("Number of Workers")
        plt.grid(True)
        plt.legend()

        if save_path:
            plt.savefig(save_path)
            print(f"Satisfaction distribution plot saved to {save_path}")
            plt.close()
        elif not self.headless:
            plt.show()
            
 
    def plot_wfh_satisfaction_by_experience(self, economy, save_path=None):
        """
        Plots WFH satisfaction distribution grouped by experience level (Junior, Mid, Senior).
        """
        levels = {"Junior": [], "Mid": [], "Senior": []}

        for firm in economy.firms:
            for worker in firm.workers:
                score = 1 - abs(worker.WFH_preference - firm.WFH_offer)
                if worker.experience <= 4:
                    levels["Junior"].append(score)
                elif 4 < worker.experience <= 9:
                   levels["Mid"].append(score)
                else:
                   levels["Senior"].append(score)
        
        # 2) Define bins, colors, and order
        bins   = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        order  = ["Junior", "Mid", "Senior"]
        colors = {
            "Junior": "#1f77b4",
            "Mid":    "#ff7f0e",
            "Senior": "#2ca02c",
        }

        # 3) Plot stacked histogram
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(
             [levels[l] for l in order],
             bins=bins,
             stacked=True,
             color=[colors[l] for l in order],
             edgecolor='black',
             alpha=0.8,
             label=order
        )

        # 4) Labels & legend
        ax.set_title("WFH Satisfaction Distribution by Experience Level (Stacked)")
        ax.set_xlabel("Satisfaction Score (1 = Perfect Match)")
        ax.set_ylabel("Number of Workers")
        ax.set_xlim(0, 1)
        ax.legend(title="Experience")
        ax.grid(True)

        # 5) Save or show
        if save_path:
            plt.savefig(save_path)
            plt.close()
            print(f"Satisfaction plot saved to {save_path}")
        elif not self.headless:
            plt.show()


    def plot_wfh_satisfaction_by_firm_size(self, economy, save_path=None):
        """
        Plots WFH satisfaction distribution grouped by firm size (Micro, Small, Medium, Large).
        """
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

         # 2) Define bins, order, and colors
        bins  = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        order = ["Micro", "Small", "Medium", "Large"]
        colors = {
           "Micro":  "#1f77b4",
           "Small":  "#ff7f0e",
           "Medium": "#2ca02c",
           "Large":  "#d62728",
        }

        # 3) Plot stacked histogram
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(
           [size_groups[s] for s in order],      # list of lists
           bins=bins,
           stacked=True,
           color=[colors[s] for s in order],
           edgecolor='black',
           alpha=0.8,
           label=[f"{s} Firms" for s in order]
        )

        # 4) Labels & legend
        ax.set_title("WFH Satisfaction Distribution by Firm Size (Stacked)")
        ax.set_xlabel("Satisfaction Score (1 = Perfect Match)")
        ax.set_ylabel("Number of Workers")
        ax.set_xlim(0, 1)
        ax.legend()
        ax.grid(True)

        # 5) Save or show
        if save_path:
            plt.savefig(save_path)
            plt.close()
            print(f"Satisfaction plot saved to {save_path}")
        elif not self.headless:
            plt.show()

    def plot_wfh_satisfaction_heatmap(self, economy, save_path=None):
        """
        Creates a 2D heatmap of average WFH satisfaction by experience level and firm size.
        """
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
                 if worker.experience <= 4:
                    level = "Junior"
                 elif 4 < worker.experience <= 9:
                    level = "Mid"
                 else:
                    level = "Senior"
                 data[level][size].append(score)

        # Compute mean satisfaction for each cell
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
        elif not self.headless:
            plt.show()



    def plot_hiring_success_vs_wfh(self, economy, save_path=None):
        """
        Creates a heatmap showing average positions filled by WFH offer level and firm size.
        """
        data = defaultdict(lambda: defaultdict(list))
        WFH_levels = [0.0, 0.35, 0.75, 1.0]

        for firm in economy.firms:
            # Get size
            if firm.name.startswith("MI"):
               size = "Micro"
            elif firm.name.startswith("S"):
               size = "Small"
            elif firm.name.startswith("M"):
               size = "Medium"
            elif firm.name.startswith("L1"):
               size = "Large"
            else:
               continue
            
            # Ensure both logs exist
            if hasattr(firm, 'wfh_hiring_log') and hasattr(firm, 'wfh_vacancy_log'):
                  for wfh_level in firm.wfh_hiring_log:
                      wfh_bucket = min(WFH_levels, key=lambda x: abs(x - wfh_level))
                      filled = firm.wfh_hiring_log.get(wfh_level, [])
                      vacancies = firm.wfh_vacancy_log.get(wfh_level, [])

                      for f, v in zip(filled, vacancies):
                         if v > 0:
                            rate = (f / v) * 100
                            data[wfh_bucket][size].append(rate)

         # Build dataframe
        df = pd.DataFrame({
        wfh: {
            size: np.mean(data[wfh][size]) if data[wfh][size] else np.nan
            for size in ['Micro', 'Small', 'Medium', 'Large']
            }
            for wfh in WFH_levels
        }).T      
        
        print("\n[DEBUG] Hiring sample counts by WFH level and firm size:")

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
        elif not self.headless:
            plt.show()


    def plot_firm_wfh_volatility(self, economy, save_path=None):
       """
       Plots average number of WFH offer changes per firm, grouped by firm size.
       """
       volatility_by_size = defaultdict(list)
 
       for firm in economy.firms:
            if not hasattr(firm, "WFH_history"):
               continue  # Skip if not tracked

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
       plt.axhline(0, color='grey', linewidth=0.8)
       plt.title("Average Number of WFH Offer Changes by Firm Size")
       plt.ylabel("Average WFH Offer Changes (per firm)")
       plt.xlabel("Firm Size")
       for bar, val in zip(bars, avg_changes):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05, f"{val:.2f}", ha='center', va='bottom', fontsize=10, color='black')

       plt.grid(axis='y', linestyle='--', alpha=0.4)
       plt.tight_layout()

       if save_path:
            plt.savefig(save_path)
            plt.close()
            print(f"WFH volatility plot saved to {save_path}")
       elif not self.headless:
            plt.show()


    def plot_firm_preferred_wfh_strategy(self, economy, save_path=None):
        """
        Plots the average WFH offer associated with the firm's preferred (most successful)
        WFH-related strategy, grouped by firm size.
        """
        firm_sizes = {"Micro": [], "Small": [], "Medium": [], "Large": []}
        wfh_strategies = {"strategy_2", "lower_WFH"}

        for firm in economy.firms:
            # Identify firm size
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

             # Get preferred strategy
            preferred = firm.learning_memory.get("preferred_strategy")

            if preferred in wfh_strategies:
                # Current WFH_offer reflects the last value after strategy application
                firm_sizes[size].append(firm.WFH_offer)

        # Calculate average WFH offer per firm size (based on preferred strategy)
        size_labels = ["Micro", "Small", "Medium", "Large"]
        avg_best_wfh = [
            np.mean(firm_sizes[size]) if firm_sizes[size] else 0 for size in size_labels
        ]

        # Plot
        plt.figure(figsize=(8, 5))
        bars = plt.bar(size_labels, avg_best_wfh, color='mediumorchid', edgecolor='black')
        plt.ylim(0, 1.1)
        plt.title("Average WFH Offer of Preferred WFH Strategy by Firm Size")
        plt.ylabel("WFH Offer")
        plt.xlabel("Firm Size")
        for bar, val in zip(bars, avg_best_wfh):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{val:.2f}", 
                 ha='center', va='bottom')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path)
            plt.close()
            print(f"Preferred WFH strategy plot saved to {save_path}")
        elif not self.headless:
           plt.show()


    def plot_strategy_distribution_by_firm_size(self, economy, save_path=None):
        """
        Plots the count of firms per preferred strategy, grouped by firm size.
        """
        import seaborn as sns

        # Initialise counts
        data = {
             "Micro": [],
             "Small": [],
             "Medium": [],
             "Large": []
         }

        for firm in economy.firms:
            # Identify size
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

            strategy = firm.learning_memory.get("preferred_strategy", "None")
            data[size].append(strategy if strategy else "None")

         # Convert to DataFrame for seaborn

        records = []
        for size, strategies in data.items():
             for strategy in strategies:
                 records.append({"Firm Size": size, "Preferred Strategy": strategy})

        df = pd.DataFrame(records)

        plt.figure(figsize=(10, 6))
        sns.countplot(data=df, x="Firm Size", hue="Preferred Strategy", palette="Set2", edgecolor='black')

        plt.title("Distribution of Preferred Strategies by Firm Size")
        plt.ylabel("Number of Firms")
        plt.xlabel("Firm Size")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path)
            plt.close()
            print(f"Strategy distribution plot saved to {save_path}")
        elif not self.headless:
            plt.show()
