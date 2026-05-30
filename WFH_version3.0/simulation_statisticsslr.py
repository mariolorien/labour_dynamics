import os
import matplotlib
import os
if os.environ.get("DISPLAY", "") == "":
    matplotlib.use("Agg")  # Safe for headless
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns 
from collections import defaultdict, Counter

class StatisticsSLR:
    def __init__(self, economy, headless= True):
        self.economy = economy
        self.unemployment_by_cycle = {}
        self.headless = True
        self.monte_carlo_strategy_data = {
             "Micro": defaultdict(lambda: {"filled": 0, "attempts": 0}),
             "Small": defaultdict(lambda: {"filled": 0, "attempts": 0}),
             "Medium": defaultdict(lambda: {"filled": 0, "attempts": 0}),
             "Large": defaultdict(lambda: {"filled": 0, "attempts": 0})
             }
        self.mc_preferred_strategy_counts = {
              "Micro": defaultdict(int),
              "Small": defaultdict(int),
              "Medium": defaultdict(int),
              "Large": defaultdict(int),
             }



    def plot_firm_learning_outcomes(self, firms, output_dir="output"):

         strategy_labels = {
             "strategy_1": "Increase Wage",
             "strategy_2": "Increase WFH",
             "lower_WFH": "Decrease WFH"
         }

         firm_sizes = ["Micro", "Small", "Medium", "Large"]
         firm_groups = defaultdict(list)

         # === Group firms by size
         for firm in firms:
             if firm.name.startswith("MI"):
                 firm_groups["Micro"].append(firm)
             elif firm.name.startswith("S"):
                 firm_groups["Small"].append(firm)
             elif firm.name.startswith("M"):
                 firm_groups["Medium"].append(firm)
             elif firm.name == "L1":
                 firm_groups["Large"].append(firm)

         os.makedirs(output_dir, exist_ok=True)

         # === Plot 1: Preferred Strategy Counts
         for size in firm_sizes:
             firms_in_group = firm_groups.get(size, [])
             preferred_counts = Counter()

             for firm in firms_in_group:
                 preferred = firm.learning_memory.get("preferred_strategy", None)
                 if preferred:
                     preferred_counts[strategy_labels.get(preferred, preferred)] += 1

             # Pie chart if more than 30 micro firms to avoid unreadable y-ticks
             if size == "Micro" and sum(preferred_counts.values()) > 30:
                 plt.figure(figsize=(8, 6))
                 plt.title(f"{size} Firms: Preferred Strategy Distribution")
                 plt.pie(
                         preferred_counts.values(), 
                         labels=preferred_counts.keys(), 
                         autopct='%1.1f%%', 
                         startangle=140
                         )
                 plt.tight_layout()
                 plt.savefig(f"{output_dir}/{size.lower()}_preferred_strategy_pie.png")
                 plt.close()

             if size == "Large":
              # Only one firm → print to log or file
                 if firms_in_group:
                     firm = firms_in_group[0]
                     chosen = firm.learning_memory.get("preferred_strategy", "None")
                     chosen_label = strategy_labels.get(chosen, chosen)
                     with open(f"{output_dir}/large_firm_preferred_strategy.txt", "w") as f:
                       f.write(f"L1 preferred strategy: {chosen_label}\n")
             else:
                 if not preferred_counts:
                    continue

                 # Create bar plot
                 plt.figure(figsize=(8, 5))
                 bars = sns.barplot(x=list(preferred_counts.keys()), y=list(preferred_counts.values()), hue = list(preferred_counts.keys()),  palette="Set2", legend = False)
                 plt.title(f"{size} Firms: Preferred Strategy Count")
                 plt.ylabel("Number of Firms")
                 plt.xlabel("Preferred Strategy")
                 plt.xticks(rotation=15)

                 # Set y-axis to integer ticks only
                 max_count = max(preferred_counts.values())
                 plt.yticks(range(0, max_count + 1, 5))

                 # Annotate bars with counts
                 for bar, count in zip(bars.patches, preferred_counts.values()):
                     height = bar.get_height()
                     bars.annotate(f"{count}", 
                              (bar.get_x() + bar.get_width() / 2, height),
                              ha='center', va='bottom', fontsize=10)

                 plt.tight_layout()
                 plt.savefig(f"{output_dir}/{size.lower()}_preferred_strategy.png")
                 plt.close()

         # === Plot 2: Strategy Success Rate
         for size in firm_sizes:
             firms_in_group = firm_groups.get(size, [])
             strat_success = defaultdict(lambda: {'filled': 0, 'attempts': 0})

             for firm in firms_in_group:
                 for strat, data in firm.learning_memory.get("strategy_performance", {}).items():
                     strat_success[strategy_labels.get(strat, strat)]["filled"] += data.get("filled_positions", 0)
                     strat_success[strategy_labels.get(strat, strat)]["attempts"] += data.get("attempts", 0)

             if size == "Large":
              # Just print success rates
                 with open(f"{output_dir}/large_firm_strategy_success.txt", "w") as f:
                     for strat, result in strat_success.items():
                         f.write(f"{strat}: {result['filled']} filled / {result['attempts']} attempts\n")
             else:
                 if not strat_success:
                     continue

                 # Prepare plot data
                 strategies = []
                 success_rates = []
                 labels = []

                 for strat, result in strat_success.items():
                     filled = result["filled"]
                     attempts = result["attempts"]
                     rate = filled / attempts if attempts > 0 else 0
                     strategies.append(strat)
                     success_rates.append(rate)
                     labels.append(f"{filled}/{attempts}")

                 # Create bar plot
                 plt.figure(figsize=(8, 5))
                 bars = sns.barplot(x=strategies, y=success_rates, hue = strategies, palette="Set2", legend = False)
                 plt.title(f"{size} Firms: Strategy Success Rate")
                 plt.ylabel("Success Rate (Filled / Attempts)")
                 plt.ylim(0, 1.0)
                 plt.xlabel("Strategy")

                  # Annotate bars with counts
                 for bar, rate, label in zip(bars.patches, success_rates, labels):
                     height = bar.get_height()
                     bars.annotate(f"{label}\n({rate:.0%})", 
                            (bar.get_x() + bar.get_width() / 2, height),
                             ha='center', va='bottom', fontsize=10)

                 plt.tight_layout()
                 plt.savefig(f"{output_dir}/{size.lower()}_strategy_success_rate.png")
                 plt.close()


    def track_unemployment_rate(self, cycle):
        total_employed = sum(len(firm.workers) for firm in self.economy.firms)
        total_unemployed = len(self.economy.unemployed_workers)
        labor_force = total_employed + total_unemployed
        unemployment_rate = total_unemployed / labor_force if labor_force > 0 else 0.0
        self.unemployment_by_cycle[cycle] = unemployment_rate

    def save_unemployment_plot(self):
        if not self.unemployment_by_cycle:
            return

        cycles = sorted(self.unemployment_by_cycle.keys())
        rates = [self.unemployment_by_cycle[c] for c in cycles]

        fig, ax = plt.subplots()
        ax.plot(cycles, rates, marker='o', color='blue')
        ax.set_title("Unemployment Rate Over Cycles")
        ax.set_xlabel("Cycle")
        ax.set_ylabel("Unemployment Rate")
        ax.grid(True)

        os.makedirs("output", exist_ok=True)
        plt.savefig("output/unemployment_rate.png")
        plt.close(fig)

    def generate_strategy_summary_table(self, strategy_summary):
        summary_data = []
        for size, firms in strategy_summary.items():
            if firms:
                avg_final_wage = sum(f['final_wage_multiplier'] for f in firms) / len(firms)
                avg_final_wfh = sum(f['final_WFH_offer'] for f in firms) / len(firms)
                avg_initial_wage = sum(f['initial_wage_multiplier'] for f in firms) / len(firms)
                avg_initial_wfh = sum(f['initial_WFH_offer'] for f in firms) / len(firms)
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
        return summary_data, pd.DataFrame(summary_data)

    def plot_strategy_evolution(self, strategy_evolution, total_cycles):
        cycles = list(range(1, total_cycles + 1))
        os.makedirs("output", exist_ok=True)

        # Plot 1: WFH Offer Evolution
        fig1, ax1 = plt.subplots()
        for size, data in strategy_evolution.items():
            y = data.get("WFH_offer", [])
            if len(y) == len(cycles):
                ax1.plot(cycles, y, label=size)
        ax1.set_title("WFH Offer Evolution by Firm Size")
        ax1.set_xlabel("Cycle")
        ax1.set_ylabel("Average WFH Offer")
        ax1.legend()
        ax1.grid(True)
        plt.tight_layout()
        
        if self.headless:
            fig1.savefig("output/wfh_offer_evolution.png")
            plt.close(fig1)
        else:
            plt.show()


        # Plot 2: Wage Multiplier Evolution
        fig2, ax2 = plt.subplots()
        for size, data in strategy_evolution.items():
            y = data.get("wage_multiplier", [])
            if len(y) == len(cycles):
                ax2.plot(cycles, y, label=size)
        ax2.set_title("Wage Multiplier Evolution by Firm Size")
        ax2.set_xlabel("Cycle")
        ax2.set_ylabel("Average Wage Multiplier")
        ax2.legend()
        ax2.grid(True)
        plt.tight_layout()
        
        if self.headless:
            fig2.savefig("output/wage_multiplier_evolution.png")
            plt.close(fig2)
        else:
            plt.show()

    def generate_wfh_preference_summary(self):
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
            firm_wfh_counts[category][firm.WFH_offer] += 1

        worker_wfh_counts = {
            "Junior": Counter(),
            "Mid": Counter(),
            "Senior": Counter()
        }
        all_workers = [w for f in self.economy.firms for w in f.workers] + self.economy.unemployed_workers
        for worker in all_workers:
            if worker.experience <= 2:
                level = "Junior"
            elif 2 < worker.experience <= 5:
                level = "Mid"
            else:
                level = "Senior"
            worker_wfh_counts[level][worker.WFH_preference] += 1

        return firm_wfh_counts, worker_wfh_counts

    def compute_WFH_strategy_distribution(self):
        firm_distribution = {'Micro': [], 'Small': [], 'Medium': [], 'Large': []}
        for firm in self.economy.firms:
            if firm.name.startswith('MI'):
                firm_distribution['Micro'].append(firm.WFH_offer)
            elif firm.name.startswith('S'):
                firm_distribution['Small'].append(firm.WFH_offer)
            elif firm.name.startswith('M'):
                firm_distribution['Medium'].append(firm.WFH_offer)
            elif firm.name == 'L1':
                firm_distribution['Large'].append(firm.WFH_offer)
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
            worker_distribution[group].append(worker.WFH_preference)
        worker_counts = {level: dict(Counter(values)) for level, values in worker_distribution.items()}
        return firm_counts, worker_counts


    def aggregate_monte_carlo_summary(self, summary):
        # Initialise containers if not already present
         if not hasattr(self, "mc_strategy_success_by_size"):
              self.mc_strategy_success_by_size = defaultdict(lambda: defaultdict(lambda: {"filled": 0, "attempts": 0}))
         if not hasattr(self, "mc_preferred_strategy_counts"):
               self.mc_preferred_strategy_counts = defaultdict(Counter)

         # Loop through each firm size category
         for size, data in summary.items():
             strategy_data = data.get("strategy_success", {})
             preferred = data.get("preferred_strategy", {})

         for strat, metrics in strategy_data.items():
             self.mc_strategy_success_by_size[size][strat]["filled"] += metrics.get("filled", 0)
             self.mc_strategy_success_by_size[size][strat]["attempts"] += metrics.get("attempts", 0)

             self.mc_preferred_strategy_counts[size].update(preferred)


    def plot_monte_carlo_strategy_success(self, output_dir="mc_output"):
         for size, strat_success in self.monte_carlo_strategy_data.items():
             strategies = []
             success_rates = []
             labels = []

             for strat, result in strat_success.items():
                  filled = result["filled"]
                  attempts = result["attempts"]
                  rate = filled / attempts if attempts > 0 else 0
                  strategies.append(strat)
                  success_rates.append(rate)
                  labels.append(f"{filled}/{attempts}")

             if not strategies:
                    continue


             plt.figure(figsize=(8, 5))
             bars = sns.barplot(x=strategies, y=success_rates, hue=strategies, dodge=False, palette="Set2", legend=False)
             plt.title(f"{size} Firms: Strategy Success Rate")
             plt.ylabel("Success Rate (Filled / Attempts)")
             plt.ylim(0, 1.0)
             plt.xlabel("Strategy")

             for bar, rate, label in zip(bars.patches, success_rates, labels):
                   height = bar.get_height()
                   bars.annotate(f"{label}\n({rate:.0%})", 
                                 (bar.get_x() + bar.get_width() / 2, height),
                                  ha='center', va='bottom', fontsize=10)

             plt.tight_layout()
             plt.savefig(f"{output_dir}/{size.lower()}_strategy_success_rate.png")
             plt.close()

    def plot_monte_carlo_preferred_strategy(self, output_dir="mc_output"):
         for size, preferred_counts in self.mc_preferred_strategy_counts.items():
             strategies = list(preferred_counts.keys())
             counts = list(preferred_counts.values())

             max_count = max(counts) if counts else 0

             plt.figure(figsize=(8, 5))
             bars = sns.barplot(x=strategies, y=counts, hue=strategies, dodge=False, palette="Set2", legend=False)
             plt.title(f"{size} Firms: Preferred Strategy Count")
             plt.ylabel("Number of Firms")
             plt.xlabel("Preferred Strategy")
             plt.xticks(rotation=15)
             plt.yticks(range(0, max_count + 2))

             for bar, count in zip(bars.patches, counts):
                 height = bar.get_height()
                 bars.annotate(f"{count}", 
                          (bar.get_x() + bar.get_width() / 2, height),
                          ha='center', va='bottom', fontsize=10)

             plt.tight_layout()
             plt.savefig(f"{output_dir}/{size.lower()}_preferred_strategy.png")
             plt.close()
