import numpy as np
import random
import csv
import os
import time
from collections import defaultdict

from config import INITIAL_WORKER_WAGE_RANGES, WFH_LEVELS
from simulation_statistics import Statistics
from firm import Firm
from job_board import Job_Board
from worker import WorkerAgent
from logger import initialize_logger


def closest_wfh_level(value):
    return min(WFH_LEVELS, key=lambda level: abs(level - value))


def firm_size_category(firm):
    if firm.name.startswith('MI'):
        return 'micro'
    if firm.name.startswith('S'):
        return 'small'
    if firm.name.startswith('M'):
        return 'medium'
    if firm.name.startswith('L'):
        return 'large'
    return None


# Economy Class (HEADLESS / TERMINAL-ONLY)
class Economy:
    def __init__(self, cycles, total_cycles=None, run_number=None, seed=None, headless=True):
        self.cycles = cycles
        self.total_cycles = total_cycles if total_cycles is not None else cycles
        self.run_number = run_number

        # Headless mode (saves plots to disk; no GUI anywhere)
        self.headless = headless

        # Core state
        self.firms = []
        self.firms_dict = {}  # Dictionary for fast lookups
        self.unemployed_workers = []
        self.statistics = Statistics(self)

        # Offer & worker tracking
        self.total_offers_made = 0
        self.workers_with_offers = set()
        self.current_cycle = 0
        self.offer_history = defaultdict(lambda: {"offers_sent": [], "offers_accepted": [], "offers_rejected": []})

        # IDs & job board
        self.worker_id_counter = 1
        self.job_board = Job_Board(self)

        # Strategy evolution time series
        self.strategy_evolution = {
            "Micro": {"wage_multiplier": [], "WFH_offer": []},
            "Small": {"wage_multiplier": [], "WFH_offer": []},
            "Medium": {"wage_multiplier": [], "WFH_offer": []},
            "Large": {"wage_multiplier": [], "WFH_offer": []}
        }

        self.worker_hiring_logs = []

        self.logger = initialize_logger(
            logger_name='Economy',
            log_dir=os.path.join(os.getcwd(), 'output'),
            log_filename='economy.txt',
        )

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    # --------- LOGGING (terminal + file) ----------
    def update_log(self, message: str):
        """
        Safe logging helper usable from anywhere.
        Writes to file logger and prints to terminal.
        """
        try:
            self.logger.info(message)
        except Exception:
            pass
        # Always echo to terminal for CLI runs
        print(message)

    def get_next_worker_id(self):
        next_id = self.worker_id_counter
        self.worker_id_counter += 1
        return f"Worker_{next_id}"

    def run_simulation(self):
        """
        Control the overall timeline and run each cycle.
        """
        print(f"Starting simulation for {self.cycles} cycles.")
        for cycle in range(1, self.cycles + 1):
            print(f"\n=== Starting Cycle {cycle} ===")
            self.run_cycle(cycle)
        print("\nSimulation completed.")

    def get_firm_by_id(self, firm_id):
        """
        Retrieve firm details by ID or name.
        """
        if firm_id in self.firms_dict:
            return self.firms_dict[firm_id]
        return next(
            (f for f in self.firms if str(f.id) == str(firm_id) or f.name.lower() == str(firm_id).lower()),
            None,
        )

    def get_worker_by_id(self, worker_id):
        """
        Retrieve worker by ID among unemployed + employed.
        """
        for w in self.unemployed_workers + [w for firm in self.firms for w in firm.workers]:
            if str(w.id) == str(worker_id):
                return w
        return None

    def initialize_population(self):
        """
        Create the initial population of firms and unemployed workers.
        """
        self.create_micro_firms()
        self.create_small_firms()
        self.create_medium_firms()
        self.create_large_firm()
        self.create_unemployed_force()

    def log_hired_workers(self, cycle):
        """
        Logs details of workers who accepted job offers during the cycle.
        Includes information about firms, positions, and unfilled positions.
        """
        hired_workers = []
        firms_with_unfilled_positions = []

        for worker in self.workers_with_offers:
            if worker.current_firm:
                firm = worker.current_firm if hasattr(worker, "current_firm") else None
                if firm and not isinstance(firm, str):
                    hired_workers.append({
                        "Worker ID": worker.id,
                        "Firm Name": firm.name,
                        "Position Level": self.get_position_level(worker.experience),
                        "Current Wage": worker.current_wage,
                        "WFH Offer": firm.WFH_offer,
                    })

        # Check for unfilled positions
        for firm in self.firms:
            unfilled_positions = getattr(firm, "open_positions", 0)
            if unfilled_positions > 0:
                firms_with_unfilled_positions.append({
                    "Firm Name": firm.name,
                    "Unfilled Positions": unfilled_positions,
                })

        self.logger.info(f"Cycle {cycle}: Summary of hired workers:")
        for w in hired_workers:
            self.logger.info(
                f"   - Worker {w['Worker ID']} accepted a position at Firm {w['Firm Name']} "
                f"as a {w['Position Level']} with a wage of £{w['Current Wage']:.2f} "
                f"and WFH offer of {w['WFH Offer']}."
            )

        if firms_with_unfilled_positions:
            self.logger.info(f"Cycle {cycle}: Firms with unfilled positions:")
            for rec in firms_with_unfilled_positions:
                self.logger.info(
                    f"   - Firm {rec['Firm Name']} has {rec['Unfilled Positions']} unfilled position(s)."
                )
        else:
            self.logger.info(f"Cycle {cycle}: No firms have unfilled positions.")

    def get_position_level(self, experience):
        if experience < 4:
            return "Junior"
        elif 4 <= experience <= 9:
            return "Mid-level"
        else:
            return "Experienced"

    def run_cycle(self, cycle):
        """
        Execute a single simulation cycle (headless).
        """
        def log(msg: str):
            self.update_log(msg)

        log(f"Running Cycle {cycle}")
        if getattr(self, 'run_number', None):
            log(f"📦 Monte Carlo Run {self.run_number} — Cycle {cycle} of {self.total_cycles}")
        else:
            log(f"📦 Single Simulation — Cycle {cycle} of {self.total_cycles}")

        self.logger.info(f"Running Cycle {cycle}")
        firms_data = []
        workers_data = []
        firms_that_posted_jobs = []
        firms_that_hired = []
        firms_that_did_nothing = []

        # Reset per-cycle hiring messages so the cycle summary is not cumulative.
        self.worker_hiring_logs = []

        self.current_time = cycle
        start_time = time.time()

        all_workers = [worker for firm in self.firms for worker in firm.workers] + self.unemployed_workers
        all_firms = [firm for firm in self.firms]
        self.logger.info(
            f"Total workers: {len(all_workers)} (Employed: {sum(len(firm.workers) for firm in self.firms)}, Unemployed: {len(self.unemployed_workers)})"
        )

        initial_worker_counts = {firm.id: len(firm.workers) for firm in self.firms}

        if cycle != 1:
            # Step 0: Reset job applications
            step0_start = time.time()
            for worker in all_workers:
                worker.expectation_adjusted_this_cycle = False
                worker.reset_job_search()
            for firm in all_firms:
                firm.job_applications.clear()
                firm.application_by_position.clear()
                firm.heaps_by_position.clear()
                firm.applicant_counters.clear()
                firm.rejected_applicants = []
                firm.offers_made = []
                firm.job_offers = []
            log(f"Step 0  === Reset Job Applications for the next cycle — {time.time() - step0_start:.2f}s")

            # Step 0.5: Firms adapt strategies before creating job ads
            step05_start = time.time()
            for firm in all_firms:
                firm.filled_positions = []
            for firm in all_firms:
                firm.apply_strategy_changes()
            log(f"Step 0.5  === Firms adapted strategies before hiring — {time.time() - step05_start:.2f}s")

        # Step 1: Calculate and create job ads
        step1_start = time.time()
        job_ads = []
        for firm in all_firms:
            ads_tuple = firm.calculate_and_create_job_ads(current_time=self.current_time)
            if ads_tuple:
                if isinstance(ads_tuple, tuple):
                    firm_ads = ads_tuple[0]
                else:
                    firm_ads = ads_tuple
                job_ads.extend(firm_ads)
                if firm_ads:
                    self.logger.debug(f"{len(firm_ads)} job ads created for firm {firm.name}")
                    firms_that_posted_jobs.append(firm)
        log(f"Step 1  === Creating jobs based on growth — {time.time() - step1_start:.2f}s")

        # Step 2: Collect job advertisements
        step2_start = time.time()
        board_ads = self.job_board.collect_job_advertisements()
        log(f"Step 2  === Collecting job advertisements — {time.time() - step2_start:.2f}s")

        # Step 3: Assign random job ads to workers
        step3_start = time.time()
        self.job_board.assign_random_jobs_to_workers(all_workers)
        log(f"Step 3  === Define Job Ads Visibility — {time.time() - step3_start:.2f}s")

        # Step 4: Workers receive their job ads
        step4_start = time.time()
        for worker in all_workers:
            worker.receive_job_ads(worker.initial_jobs_to_consider)
        log(f"Step 4  === Workers visualise job ads — {time.time() - step4_start:.2f}s")

        # Step 5: Workers send applications
        step5_start = time.time()
        for worker in all_workers:
            worker.send_applications_to_firms()
        log(f"Step 5  === Workers send applications to their preferred firms — {time.time() - step5_start:.2f}s")

        # Step 6: Firms evaluate and respond
        step6_start = time.time()
        for firm in all_firms:
            firm.prepare_heaps()
            firm.evaluate_applications(cycle)
            firm.reject_remaining_applicants(cycle)
        self.calculate_offers_per_cycle(cycle)
        log(f"Step 6  === Firms reply to their preferred candidates — {time.time() - step6_start:.2f}s")

        # Who got offers?
        worker_offer_count = {}
        for firm in self.firms:
            for offer in getattr(firm, "offers_made", []):
                worker = offer if hasattr(offer, 'id') else None
                if worker:
                    worker_id = worker.id
                    worker_offer_count[worker_id] = worker_offer_count.get(worker_id, 0) + 1

        total_offers_tracked = sum(worker_offer_count.values())
        log(f"Total offers tracked across all workers: {total_offers_tracked}")

        # Step 7: Workers decide
        step7_start = time.time()
        for worker in all_workers:
            worker.finalize_decision(cycle)
            if not worker.is_employed:
                worker.cycles_unemployed += 1
            else:
                worker.cycles_unemployed = 0
                worker.is_desperate = False

        accepted_offers = sum(1 for worker in all_workers if worker.current_firm)

        # Diagnostic: check whether any worker appears in more than one firm.
        firm_worker_entries = [worker for firm in self.firms for worker in firm.workers]
        unique_worker_objects = set(id(worker) for worker in firm_worker_entries)
        duplicate_memberships = len(firm_worker_entries) - len(unique_worker_objects)

        message = (
            f"Cycle {cycle}: Worker entries in firms = {len(firm_worker_entries)}, "
            f"unique worker objects = {len(unique_worker_objects)}, "
            f"duplicate firm memberships = {duplicate_memberships}"
        )
        print(message)
        self.logger.info(message)

        self.logger.info(f"Cycle {cycle}: Total offers accepted: {accepted_offers}")

        log(f"\n=== Workers Hired in Cycle {cycle} ===")
        for message in self.worker_hiring_logs:
            log(message)

        # New hires per firm
        for firm in all_firms:
            new_hires = len(firm.workers) - initial_worker_counts[firm.id]
            if new_hires > 0:
                firms_that_hired.append((firm, new_hires))
            else:
                firms_that_did_nothing.append(firm)

        self.log_hired_workers(cycle)
        log(f"Step 7  === Candidates choose between one or more offers — {time.time() - step7_start:.2f}s")

        # Step 7.8: Offer surplus
        step78_start = time.time()
        self.track_offers_per_cycle(cycle=cycle)
        self.analyse_job_offer_surplus(cycle)
        log(f"Step 78  === Analysed Job Offer Surplus — {time.time() - step78_start:.2f}s")

        # Step 8: Update workers status
        step8_start = time.time()
        for worker in all_workers:
            worker.gain_experience()
            worker.increment_age()
            worker.utility = worker.calculate_utility_function(worker.current_wage)

        self.batch_log_workers_utility(cycle, all_workers)
        log(f"Step 8  === Update workers' status — {time.time() - step8_start:.2f}s")

        # Step 8.5: Worker strategies
        step85_start = time.time()
        for worker in all_workers:
            worker.check_and_lower_expectations()
        log(f"Step 8.5  === Update workers strategies — {time.time() - step85_start:.2f}s")

        # Step 9: Stats
        step9_start = time.time()
        if self.statistics:
            self.statistics.track_unemployment_rate(cycle)
        log(f"Step 9  === Saving statistics — {time.time() - step9_start:.2f}s")

        # Step 10: Save CSV outputs
        step10_start = time.time()
        self.save_firm_data_to_csv(firms_data, cycle)
        self.save_worker_data_to_csv(workers_data, cycle)
        self.save_all_job_ads_to_csv(board_ads, cycle)
        self.export_rejection_records(cycle)
        log(f"Step 10  === Save results — {time.time() - step10_start:.2f}s")

        # Step 12: Update firm-level metrics
        step12_start = time.time()
        firm_data = {}
        for firm in all_firms:
            unfilled_positions = firm.open_positions - len(getattr(firm, 'filled_positions', []))
            if unfilled_positions >= 0 and firm.job_ads is not None:
                self.logger.debug(f"✅ Firm {firm.name} (ID: {firm.id}) meets criteria - updating metrics.")
                firm.update_worker_wage(cycle)
                firm.calculate_labor_costs()
                firm.calculate_Cobb_Douglas()
                firm.calculate_revenue(price_per_unit=137.5)
                firm.update_revenue_growth(growth_rate=firm.growth_rate)
                firm.data = firm.calculate_firm_profits()
            else:
                self.logger.debug(
                    f"Firm {firm.name} (ID: {firm.id}) SKIPPED metrics update. "
                    f"Posted Jobs: {len(firm.job_ads)}, Unfilled Positions: {unfilled_positions}"
                )

        firm_data['Year'] = f"Year{cycle}"
        firms_data.append(firm_data)

        workers_data = []
        for firm in all_firms:
            for worker in firm.workers:
                workers_data.append({
                    'Firm Name': firm.name,
                    'Worker ID': worker.id,
                    'Age': worker.age,
                    'Experience': worker.experience,
                    'Current Wage': worker.current_wage
                })

        log(f"Step 12  === Update Firms Metrics - Whole Economy — {time.time() - step12_start:.2f}s")
        self.logger.info(f"Cycle {cycle} completed.")

        # Step 13: Firms log hiring results and adapt strategy
        step13_start = time.time()
        struggling_firms = []
        for firm in all_firms:
            hiring_results = firm.check_hiring_success()
            firm.apply_strategy_changes(hiring_results)  # Update strategy based on hiring results

            if getattr(firm, "hiring_failures", 0) >= 3:
                struggling_firms.append(firm)

        self.update_strategy_evolution(cycle)

        if struggling_firms:
            self.logger.info("=== Firms Struggling to Hire Over Multiple Cycles ===")
            for f in struggling_firms:
                self.logger.info(f"Firm {f.name} (ID: {f.id}) has {f.hiring_failures} consecutive hiring failures!")

        log(f"Step 13  === Firms logged hiring results — {time.time() - step13_start:.2f}s")

        # Summary logs
        self.logger.info(f"📌 Firms That Posted Jobs: {len(firms_that_posted_jobs)}")
        for firm in firms_that_posted_jobs:
            self.logger.info(f"  - {firm.name} (ID: {firm.id}) created {len(firm.job_ads)} job ads.")

        self.logger.info(f"✅ Firms That Hired Workers: {len(firms_that_hired)}")
        for firm, new_hires in firms_that_hired:
            self.logger.info(f"  - {firm.name} (ID: {firm.id}) hired {new_hires} workers.")

        self.logger.info(f"❌ Firms That Did Nothing: {len(firms_that_did_nothing)}")
        for firm in firms_that_did_nothing:
            self.logger.info(f"  - {firm.name} (ID: {firm.id}) took no hiring action.")

        log(f"Cycle {cycle} completed.\n")

        # Final cycle summary & plots (saved to disk in headless mode)
        if cycle == self.total_cycles:
            self.logger.info("\n=== Final Strategy Snapshot by Firm Size ===\n")
            strategy_summary = {'micro': [], 'small': [], 'medium': [], 'large': []}

            for firm in self.firms:
                category = firm_size_category(firm)
                if category is None:
                    continue

                strategy_summary[category].append({
                    'name': firm.name,
                    'final_wage_multiplier': firm.wage_multiplier,
                    'final_WFH_offer': firm.WFH_offer,
                    'initial_wage_multiplier': getattr(firm, 'initial_wage_multiplier', 1.0),
                    'initial_WFH_offer': getattr(firm, 'initial_WFH_offer', 0.0)
                })

            for size, records in strategy_summary.items():
                self.logger.info(f"\n--- {size.upper()} FIRMS ---")
                for firm_data in records:
                    self.logger.info(
                        f"{firm_data['name']}: "
                        f"Start Wage x{firm_data['initial_wage_multiplier']:.2f}, "
                        f"End Wage x{firm_data['final_wage_multiplier']:.2f}, "
                        f"Start WFH {firm_data['initial_WFH_offer']:.2f}, "
                        f"End WFH {firm_data['final_WFH_offer']:.2f}"
                    )

            # Plots/tables: Statistics handles saving to ./output when economy.headless is True
            self.statistics.generate_final_strategy_subplots(strategy_summary)
            _, df_summary = self.statistics.generate_strategy_summary_table(strategy_summary)

            # End-of-run stats/plots
            self.statistics.plot_strategy_evolution(self.strategy_evolution, total_cycles=self.cycles)
            self.statistics.plot_unemployment_rate()
            self.statistics.generate_wfh_preference_summary()
            self.statistics.compute_WFH_strategy_distribution()

    def update_workers_utility(self):
        for firm in self.firms:
            for worker in firm.workers:
                worker.utility = worker.calculate_utility_function(worker.current_wage)

    def batch_log_workers(self, cycle, workers):
        batch_log_list = []
        for worker in workers:
            worker.log_status(cycle, batch_log_list)
        # NOTE: self.csv_logger is referenced in your original codebase; keep as-is if you define it elsewhere.
        # self.csv_logger(batch_log_list)
        self.logger.info(f"Cycle {cycle}: Logged {len(workers)} workers in batch mode")

    def batch_log_workers_utility(self, cycle, workers):
        log_data = []
        for worker in workers:
            log_entry = {"Cycle": cycle, "Worker ID": worker.id, "Utility": worker.utility}
            log_data.append(log_entry)

        self.logger.info(f"Batch logging utilities for {len(workers)} workers in Cycle {cycle}.")
        for entry in log_data:
            worker.csv_logger(entry)

    def print_workers_utility(self):
        for firm in self.firms:
            for worker in firm.workers:
                print(f"Worker {worker.id} has utility {worker.utility}")

    def save_firm_data_to_csv(self, firms_data, cycle):
        base_path = os.path.join(os.getcwd(), "output")
        output_filename = f"firms_data_cycle_{cycle}.csv"
        filepath = os.path.join(base_path, output_filename)

        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, mode='w', newline='') as file:
            fieldnames = ["Year", "Firm Name", "Capital", "Revenue", "Labor Costs", "Other Costs", "Surplus", "Surplus Per Worker", "WFH Offer", "Average Wage Per Worker"]
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(firms_data)
        print(f"\nFirm data saved to {filepath}")

    def save_worker_data_to_csv(self, workers_data, cycle):
        base_path = os.path.join(os.getcwd(), "output")
        output_filename = f"workers_data_cycle_{cycle}.csv"
        filepath = os.path.join(base_path, output_filename)

        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, mode='w', newline='') as file:
            fieldnames = ['Firm Name', 'Worker ID', 'Age', 'Experience', 'Current Wage']
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(workers_data)
        print(f"\nWorker data saved to {filepath}")

    def save_all_job_ads_to_csv(self, job_ads, cycle):
        base_path = os.path.join(os.getcwd(), "output")
        output_filename = f"job_ads_all_firms_cycle_{cycle}.csv"
        filepath = os.path.join(base_path, output_filename)

        try:
            if not os.path.exists(filepath):
                os.makedirs(base_path, exist_ok=True)
        except Exception as e:
            print(f"Error creating directory {base_path}: {e}")

        try:
            with open(filepath, mode='w', newline='') as file:
                fieldnames = ['job_id', 'adjusted_utility', 'firm_id', 'firm_name', 'position_level', 'wage', 'WFH_offer', 'cycle', 'WFH_intensity']
                writer = csv.DictWriter(file, fieldnames=fieldnames)
                writer.writeheader()
                if job_ads:
                    writer.writerows(job_ads)

            print(f"All job advertisements saved to {filepath}")
        except Exception as e:
            print(f"Error writing to file {filepath}: {e}")
            return

    def update_all_firms_profits(self, price_per_unit=137.5, cost_rate=0.01):
        for firm in self.firms:
            firm.calculate_firm_profits(price_per_unit, cost_rate)

    def sample_wfh_level(self, a=2, b=5):
        beta_sample = np.random.beta(a=a, b=b)
        return closest_wfh_level(beta_sample)

    def select_experience_category(self, categories, cumulative_probabilities):
        rand = random.random()
        for idx, cum_prob in enumerate(cumulative_probabilities):
            if rand <= cum_prob:
                return categories[idx]
        return categories[-1]

    def initial_worker_profile(self, category):
        if category == 'Junior':
            experience_level = random.randint(1, 4)
        elif category == 'Mid-level':
            experience_level = random.randint(5, 9)
        elif category == 'Experienced':
            experience_level = random.randint(10, 20)
        else:
            experience_level = 1
            return experience_level, 25000

        wage = random.randint(*INITIAL_WORKER_WAGE_RANGES[category])
        return experience_level, wage

    def create_firm(self, name, capital, num_workers, experience_distribution, WFH_offer, Economy=None):
        firm_id = len(self.firms)
        firm = Firm(firm_id=firm_id, name=name, capital=capital, productivity=1, WFH_offer=WFH_offer, Economy=self)

        workers = []
        categories = list(experience_distribution.keys())
        probabilities = [experience_distribution[cat] for cat in categories]
        cumulative_probabilities = [sum(probabilities[:i + 1]) for i in range(len(probabilities))]
        WFH_preference = self.sample_wfh_level(a=5, b=2)

        for worker_id_counter in range(1, num_workers + 1):
            category = self.select_experience_category(categories, cumulative_probabilities)
            experience_level, wage = self.initial_worker_profile(category)

            worker = WorkerAgent(
                agent_id=f"{name}_{worker_id_counter:03d}",
                age=random.randint(20, 60),
                experience=experience_level,
                WFH_preference=WFH_preference,
                current_firm=name,
                Economy=self
            )
            worker.current_wage = wage
            worker.is_employed = True
            workers.append(worker)

        firm.total_experience = sum(worker.experience for worker in workers)
        firm.l_hours = num_workers * 35 * 46
        firm.workers = workers

        self.firms.append(firm)
        self.firms_dict[firm.id] = firm

        self.logger.debug(f"Appending firm {firm.name} with {len(firm.workers)} worker and WFH Offer: {firm.WFH_offer}")

    def create_large_firm(self):
        experience_distribution = {'Junior': 0.20, 'Mid-level': 0.60, 'Experienced': 0.20}
        num_firms = 1

        for i in range(num_firms):
            self.create_firm(
                name=f'L{i + 1}',
                capital=337_000_000,
                num_workers=850,
                experience_distribution=experience_distribution,
                WFH_offer=self.sample_wfh_level(a=2, b=5)
            )

    def create_medium_firms(self):
        experience_distribution = {'Junior': 0.10, 'Mid-level': 0.40, 'Experienced': 0.50}
        total_employees = 0
        max_total_employees = 579
        num_firms = 6
        min_workers = 50
        max_workers = 249

        for i in range(num_firms):
            WFH_offer = self.sample_wfh_level(a=2, b=5)
            remaining_firms = num_firms - i
            remaining_employees = max_total_employees - total_employees
            max_workers_for_firm = min(max_workers, remaining_employees - (remaining_firms - 1) * min_workers)
            min_workers_for_firm = max(min_workers, remaining_employees - (remaining_firms - 1) * max_workers)

            if max_workers_for_firm < min_workers_for_firm:
                max_workers_for_firm = min_workers_for_firm

            num_workers = random.randint(min_workers_for_firm, max_workers_for_firm)
            total_employees += num_workers

            self.create_firm(
                name=f'M{i + 1}',
                capital=22_000_000,
                num_workers=num_workers,
                WFH_offer=WFH_offer,
                experience_distribution=experience_distribution
            )

    def create_small_firms(self):
        experience_distribution = {'Junior': 0.20, 'Mid-level': 0.30, 'Experienced': 0.50}
        total_employees = 0
        max_total_employees = 588
        num_firms = 29
        min_workers = 10
        max_workers = 49

        for i in range(num_firms):
            WFH_offer = self.sample_wfh_level(a=2, b=5)
            remaining_firms = num_firms - i
            remaining_employees = max_total_employees - total_employees
            max_workers_for_firm = min(max_workers, remaining_employees - (remaining_firms - 1) * min_workers)
            min_workers_for_firm = max(min_workers, remaining_employees - (remaining_firms - 1) * max_workers)

            if max_workers_for_firm < min_workers_for_firm:
                max_workers_for_firm = min_workers_for_firm

            num_workers = random.randint(min_workers_for_firm, max_workers_for_firm)
            total_employees += num_workers

            self.create_firm(
                name=f'S{i + 1}',
                capital=3_000_000,
                num_workers=num_workers,
                WFH_offer=WFH_offer,
                experience_distribution=experience_distribution
            )

    def calculate_offers_per_cycle(self, cycle):
        total_offers_received = len(self.workers_with_offers)
        self.update_log(f"\nCycle {cycle}: Total workers who received at least one offer: {total_offers_received}")
        self.update_log(f"Cycle {cycle}: Total offers made: {self.total_offers_made}")
        self.logger.info(f"Cycle {cycle}: Total workers who received at least one offer: {total_offers_received}")
        self.logger.info(f"Cycle {cycle}: Total offers made: {self.total_offers_made}")

        # Reset for next cycle
        self.total_offers_made = 0
        self.workers_with_offers = set()

    def calculate_total_employed(self):
        return sum(len(firm.workers) for firm in self.firms)

    def calculate_total_unemployed(self):
        total_unemployed = len(self.unemployed_workers)
        self.logger.info(f"The total number of unemployed workers in this cycle is {total_unemployed}")

    def create_unemployed_force(self, unemployment_rate=0.045, graduate_ratio=0.6):
        total_employed = self.calculate_total_employed()
        num_unemployed = int(total_employed * unemployment_rate)
        self.unemployed_workers = []

        num_graduates = int(num_unemployed * graduate_ratio)
        num_experienced = num_unemployed - num_graduates

        # Recent graduates
        for i in range(num_graduates):
            worker = WorkerAgent(
                agent_id=f"Unemployed_Grad_{i + 1}",
                age=random.randint(21, 25),
                experience=1,
                WFH_preference=self.sample_wfh_level(a=2, b=5),
                current_firm=None,
                Economy=self,
            )
            self.unemployed_workers.append(worker)

        # Experienced unemployed workers
        for i in range(num_experienced):
            worker = WorkerAgent(
                agent_id=f"Unemployed_Exp_{i + 1}",
                age=random.randint(26, 60),
                experience=random.randint(2, 20),
                WFH_preference=self.sample_wfh_level(a=2, b=5),
                current_firm=None,
                Economy=self,
            )
            self.unemployed_workers.append(worker)

        self.logger.info(f"Created {num_unemployed} unemployed workers: {num_graduates} graduates and {num_experienced} experienced.")

    def print_unemployed_workers(self):
        if not self.unemployed_workers:
            print("No unemployed workers created yet.")
            return
        print("Unemployed Workers:")
        for worker in self.unemployed_workers:
            print(f"ID: {worker.id}, Age: {worker.age}, Experience: {worker.experience}")

    def save_unemployed_workers_to_csv(self, cycle):
        if not self.unemployed_workers:
            print("No unemployed workers created yet.")
            return

        base_path = os.path.join(os.getcwd(), "output")
        output_filename = f"unemployed_workers_data_cycle_{cycle}.csv"
        filepath = os.path.join(base_path, output_filename)

        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, mode='w', newline='') as file:
            fieldnames = ['Worker ID', 'Age', 'Experience', 'WFH Preference']
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            for worker in self.unemployed_workers:
                writer.writerow({
                    'Worker ID': worker.id,
                    'Age': worker.age,
                    'Experience': worker.experience,
                    'WFH Preference': worker.WFH_preference
                })

        print(f"\nUnemployed Worker data saved to {filepath}")

    def create_micro_firms(self):
        experience_distribution = {'Junior': 0.66, 'Experienced': 0.34}
        total_employees = 511
        num_firms = 164
        min_workers = 1
        max_workers = 9

        l = [min_workers] * num_firms
        u = [max_workers] * num_firms
        R = total_employees - sum(l)

        num_workers_list = l.copy()
        indices = list(range(num_firms))
        random.shuffle(indices)

        for idx in indices[:-1]:
            max_k = min(u[idx] - l[idx], R)
            min_k = 0
            if max_k < min_k:
                max_k = min_k
            k = random.randint(min_k, max_k)
            num_workers_list[idx] += k
            R -= k
            if R == 0:
                break

        num_workers_list[indices[-1]] += R

        for i, num_workers in enumerate(num_workers_list):
            self.create_firm(
                name=f'MI{i + 1}',
                capital=360_000,
                WFH_offer=self.sample_wfh_level(a=2, b=5),
                num_workers=num_workers,
                experience_distribution=experience_distribution
            )

    def analyse_job_offer_surplus(self, cycle):
        unemployed = len(self.unemployed_workers)
        employed = sum(len(firm.workers) for firm in self.firms)
        total_offers = sum(len(firm.job_ads) for firm in self.firms)

        self.logger.info(
            f"Cycle {cycle}: Unemployed Workers: {unemployed}, Employed Workers: {employed}, Total Job Offers: {total_offers}"
        )

    def track_offers_per_cycle(self, cycle):
        if cycle not in self.offer_history:
            self.offer_history[cycle] = {"offers_sent": [], "offers_accepted": [], "offers_rejected": []}

        all_workers = [worker for firm in self.firms for worker in firm.workers] + self.unemployed_workers

        for firm in self.firms:
            for offer in getattr(firm, "offers_made", []):
                worker = offer if hasattr(offer, 'id') else None
                worker_id = worker.id if worker else "Unknown"
                firm_id = firm.id
                wage = getattr(offer, 'wage', "N/A") if not hasattr(offer, 'id') else "N/A"

                matched_worker = next((w for w in all_workers if w.id == worker_id), None)
                status = "Accepted" if matched_worker and matched_worker.is_employed else "Rejected"

                offer_record = {"cycle": cycle, "firm_id": firm_id, "worker_id": worker_id, "wage": wage, "status": status}
                self.offer_history[cycle]["offers_sent"].append(offer_record)

        self.logger.info(f"Cycle {cycle}: {len(self.offer_history)} job offers tracked.")
        return self.offer_history

    def inspect_offers_after_simulation(self, cycle_number):
        if cycle_number not in self.offer_history:
            print(f"⚠ No job offer data available for cycle {cycle_number}.")
            return {}

        data = self.offer_history[cycle_number]

        print(f"\n📌 Job Offer Summary for Cycle {cycle_number} 📌")
        print(f"📤 Offers Sent: {len(data['offers_sent'])}")

        for offer in data["offers_sent"]:
            print(f"   - Firm {offer['firm_id']} sent an offer to Worker {offer['worker_id']} with wage £{offer['wage']}")

        print(f"\n✅ Offers Accepted: {len(data['offers_accepted'])}")
        for offer in data["offers_accepted"]:
            print(f"   - Worker {offer['worker_id']} accepted an offer from Firm {offer['firm_id']} at wage £{offer['wage']}")

        print(f"\n❌ Offers Rejected: {len(data['offers_rejected'])}")
        for offer in data["offers_rejected"]:
            print(f"   - Worker {offer['worker_id']} rejected an offer from Firm {offer['firm_id']} at wage £{offer['wage']}")

        return data

    def export_rejection_records(self, cycle):
        base_path = os.path.join(os.getcwd(), "output")
        output_filename = f"rejection_log_cycle_{cycle}.csv"
        filepath = os.path.join(base_path, output_filename)

        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        with open(filepath, mode='w', newline='') as file:
            fieldnames = ["worker_id", "cycle", "firm_id", "job_id", "position_level"]
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()

            all_workers = self.unemployed_workers + [w for firm in self.firms for w in firm.workers]

            for worker in all_workers:
                for record in getattr(worker, "rejection_records", []):
                    row = {"worker_id": worker.id, **record}
                    writer.writerow(row)

        print(f"\nRejection records saved to {filepath}")
        self.logger.info(f"Exported all rejection records to {filepath}")

    def update_strategy_evolution(self, cycle):
        firm_size_groups = {"Micro": [], "Small": [], "Medium": [], "Large": []}

        for firm in self.firms:
            if firm.name.startswith("MI"):
                firm_size_groups["Micro"].append(firm)
            elif firm.name.startswith("S"):
                firm_size_groups["Small"].append(firm)
            elif firm.name.startswith("M"):
                firm_size_groups["Medium"].append(firm)
            elif firm.name.startswith("L"):
                firm_size_groups["Large"].append(firm)

        for size, firms in firm_size_groups.items():
            if firms:
                avg_wage = sum(f.wage_multiplier for f in firms) / len(firms)
                avg_wfh = sum(f.WFH_offer for f in firms) / len(firms)
            else:
                avg_wage, avg_wfh = 0, 0

            self.strategy_evolution[size]["wage_multiplier"].append(avg_wage)
            self.strategy_evolution[size]["WFH_offer"].append(avg_wfh)
            self.logger.info(f"[Cycle {cycle}] Strategy Evolution for {size}: wage={avg_wage:.2f}, WFH={avg_wfh:.2f}")
            self.logger.info(f"Strategy evolution updated for cycle {cycle}.")
