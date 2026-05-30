import numpy as np
import pandas as pd
import json
import random
import csv
import os
import math 
import time
from collections import defaultdict, Counter
import heapq
import seaborn as sns
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import logging
from logging import FileHandler
from simulation_statisticsslr import StatisticsSLR 
from firmslr import Firm 
from job_boardslr import Job_Board
from workerslr import WorkerAgent
from loggerslr import initialize_logger, initialize_data_logger


# Economy Class
class Economy:
    def __init__(self, cycles, total_cycles = None, run_number = None, headless= True,  seed=None, cycle_seeds = None,  gui = None):
        self.cycles = cycles
        self.total_cycles = total_cycles if total_cycles is not None else cycles
        self.run_number = run_number
        self.firms = []
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            self.random_instance = random.Random(seed)
        else:
            self.random_instance = random.Random()
        self.firms_dict = {} # Dictionary for fast lookups
        self.unemployed_workers = []
        self.statistics = StatisticsSLR(self)
        self.latest_job_ads = []  # Store the latest job ads for potential future use
        self.total_offers_made = 0 # track total offers made per cycle
        self.workers_with_offers = set() #track workers with offers in each ccyles
        self.current_cycle = 0
        self.offer_history = defaultdict(lambda: {"offers_sent": [], "offers_accepted": [], "offers_rejected": []})
        self.history =[]
        self.worker_id_counter = 1 # counter to assign worker IDs
        self.job_board = Job_Board(self)
        self.cycle_seeds = cycle_seeds or [seed] * cycles
        self.seed = seed
        if cycle_seeds is None:
        # Generate reproducible per-cycle seeds
            self.cycle_seeds = [self.random_instance.randint(1, 1_000_000) for _ in range(self.cycles)]
            seed_path = os.path.join(os.getcwd(), 'output', 'cycle_seeds.txt')
            os.makedirs(os.path.dirname(seed_path), exist_ok=True)
            with open(seed_path, 'w') as f:
                for i, s in enumerate(self.cycle_seeds, 1):
                   f.write(f"Cycle {i}: {s}\n")
        else:
            self.cycle_seeds = cycle_seeds

        
        self.strategy_evolution = {
            "Micro": {"wage_multiplier": [], "WFH_offer": []},
            "Small": {"wage_multiplier": [], "WFH_offer": []},
            "Medium": {"wage_multiplier": [], "WFH_offer": []},
            "Large": {"wage_multiplier": [], "WFH_offer": []}
        }
        self.worker_hiring_logs = []
        self.logger = initialize_logger(
            logger_name='Economy',
            log_dir= os.path.join(os.getcwd(), 'output' , 'economy'),
            log_filename='economy.txt',

        )

    print("Matplotlib version:", matplotlib.__version__)
    print("Matplotlib path:   ", matplotlib.__file__)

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
            (
                f for f in self.firms
                if str(f.id) == str(firm_id) or f.name.lower() == str(firm_id).lower()
            ),
            None
        )  
        
    def get_worker_by_id(self, worker_id, cycle=None):
        """
         Retrieve worker details by ID and cycle.
        """
        print("\n=== DEBUG: Checking Workers Stored in Simulation ===")  
        for worker in self.unemployed_workers + [w for firm in self.firms for w in firm.workers]:
             print(f"Worker ID: {worker.id}, Cycle: {getattr(worker, 'cycle', 'N/A')}")

         # Match only on worker_id, not on cycle
        worker = next(
            (w for firm in self.firms for w in firm.workers
             if str(w.id) == str(worker_id)),
            None
        )
        return worker

    def log_hired_workers(self, cycle):
        """
        Logs and optionally prints details of workers who accepted job offers during the cycle.
        Includes information about firms, positions, and unfilled positions.
        """
        hired_workers = []
        firms_with_unfilled_positions = []

        workers_with_offers = getattr(self, 'workers_with_offers', [])

        # Iterate through firms to collect hiring information
        for worker in self.workers_with_offers:
            if worker.current_firm:
                firm = self.get_firm_by_id(worker.current_firm.id)
                if not firm:
                    continue
                hired_workers.append({
                  "Worker ID": worker.id,
                  "Firm Name": firm.name,
                  "Position Level": self.get_position_level(worker.experience),
                  "Current Wage": worker.current_wage,
                   "WFH Offer": firm.WFH_offer,
                })

        # Check for unfilled positions
        for firm in self.firms:
            if firm.open_positions > 0:
                firms_with_unfilled_positions.append({
                    "Firm Name": firm.name,
                    "Unfilled Positions": firm.open_positions,
                })

        # Log the hired workers
        self.logger.info(f"Cycle {cycle}: Summary of hired workers:")
        for worker in hired_workers:
           self.logger.info(
                f"   - Worker {worker['Worker ID']} accepted a position at Firm {worker['Firm Name']} "
                f"as a {worker['Position Level']} with a wage of £{worker['Current Wage']:.2f} "
                f"and WFH offer of {worker['WFH Offer']}."
           )

        # Log unfilled positions if any
        if firms_with_unfilled_positions:
             self.logger.info(f"Cycle {cycle}: Firms with unfilled positions:")
             for firm in firms_with_unfilled_positions:
                 self.logger.info(
                     f"   - Firm {firm['Firm Name']} has {firm['Unfilled Positions']} unfilled position(s)."
                 )
        else:
            self.logger.info(f"Cycle {cycle}: No firms have unfilled positions.")

    def get_position_level(self, experience):
        """
        Helper function to determine the position level based on worker's experience.
        """
        if experience < 4:
            return "Junior"
        elif 4 <= experience <= 9:
            return "Mid-level"
        else:
            return "Experienced"


    def run_cycle(self, cycle):
        """
       
        """
        self.logger.info(f"Running Cycle {cycle}")

        # ✅ Apply per-cycle seed for reproducibility
        if self.cycle_seeds and cycle - 1 < len(self.cycle_seeds):
              self.random_instance.seed(self.cycle_seeds[cycle - 1])
              np.random.seed(self.cycle_seeds[cycle - 1])
              self.logger.info(f"🔁 Cycle {cycle} using seed {self.cycle_seeds[cycle - 1]}")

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
        self.logger.info(f"Total workers: {len(all_workers)} (Employed: {sum(len(firm.workers) for firm in self.firms)}, Unemployed: {len(self.unemployed_workers)})")

        # **Record initial number of employees before hiring**
        initial_worker_counts = {firm.id: len(firm.workers) for firm in self.firms}

        if cycle != 1:

            #Step 0: Reset job applications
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
                
                 
            self.logger.info(f"Step 0 \n === ' Reset Job Applications for the next cycle '- Completed in {time.time() - step0_start:.2f}seconds ===")

            # Step 0.5: Firms adapt strategies before creating job ads
            step05_start = time.time()
            for firm in all_firms:
                firm.filled_positions = []
            for firm in all_firms:
                firm.apply_strategy_changes()  # 🔥 Firms update hiring strategy before job ads are created
            self.logger.info(f"Step 0.5 \n === ' Firms adapted strategies before hiring '- Completed in {time.time() - step05_start:.2f} seconds ===")

        # Step 1: Calculate and create job ads
        step1_start = time.time()
        for firm in all_firms:
            job_ads = firm.calculate_and_create_job_ads(current_time=self.current_time)
            if job_ads:
                self.logger.debug(f"{len(job_ads)} job ads created for firm {firm.name}")
                firms_that_posted_jobs.append(firm) # track firms that posted jobs
        self.logger.info(f"Step 1 \n- === ' Creating jobs based on growth'- completed in {time.time() - step1_start:.2f} seconds === ")

        # Step 2: Collect job advertisements
        step2_start = time.time()
        
        job_ads = self.job_board.collect_job_advertisements()
        self.latest_job_ads = job_ads  # Store the latest job ads for potential future use
        self.logger.info(f"Step 2 \n === ' Collecting job advertisements' - completed in {time.time() - step2_start:.2f} seconds ===")


        # Step 3: Assign random job ads to workers
        step3_start = time.time()
        self.job_board.assign_random_jobs_to_workers(all_workers)
        self.logger.info(f"Step 3 \n === ' Define Job Ads Visibility ' - completed in {time.time() - step3_start:.2f} seconds ===")

        # Step 4: Workers receive their job offers
        step4_start = time.time()
        for worker in all_workers:
            worker.receive_job_ads(worker.initial_jobs_to_consider)
        self.logger.info(f"Step 4 \n- ===' Workers visualise job ads - completed in {time.time() - step4_start:.2f} seconds ===")

        # Step 5: Worker send their preferred options back to firms
        step5_start = time.time()
        for worker in all_workers:
            worker.send_applications_to_firms()
        self.logger.info(f"Step 5 \n === ' Workers send applications to their preferred firms - completed in {time.time() - step5_start:.2f} seconds ===")

        # Step 6: Firms reply to their preferred candidates and reject the others
        step6_start = time.time()
        for firm in all_firms:
            firm.prepare_heaps()
            firm.evaluate_applications(cycle)
            firm.reject_remaining_applicants(cycle)
        self.calculate_offers_per_cycle(cycle)
        self.logger.info(f"Step 6 \n ===' Firms reply to their preferred candidates'- completed in {time.time() - step6_start:.2f} seconds === ")

        worker_offer_count = {}

        for firm in self.firms:
            for offer in firm.offers_made:
               # Handle both dictionary-style and object-style offers
                if isinstance(offer, dict):  # If offer is a dictionary
                    worker = offer.get("worker", None)
                else:  # If offer is a WorkerAgent object
                    worker = offer

                if worker:  # Ensure worker is not None
                    worker_id = worker.id
                    worker_offer_count[worker_id] = worker_offer_count.get(worker_id, 0) + 1

        # Check if the sum matches the total offers made.
        # Keep this as a compact diagnostic rather than logging every worker.
        total_offers_tracked = sum(worker_offer_count.values())
        self.logger.info(f"Total offers tracked across all workers: {total_offers_tracked}")


        # Step 7: Applicants reply to firms and if acccepted the offer, their status changes
        step7_start = time.time()
        for worker in all_workers:
            worker.finalize_decision(cycle)
            if not worker.is_employed:
                worker.cycles_unemployed +=1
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

        self.logger.info(f"\n=== Workers Hired in Cycle {cycle} ===\n")
        for message in self.worker_hiring_logs:
                self.logger.info(message)
             
        
        #**Calculate actual number of new hires per firm**
        for firm in all_firms:
             new_hires = len(firm.workers) - initial_worker_counts[firm.id]
             if new_hires > 0:
               firms_that_hired.append((firm, new_hires))  # Store firm and new hires count
             else:
                firms_that_did_nothing.append(firm)

        self.log_hired_workers(cycle)  # Summary of the hires for this cycle

        self.logger.info(f"Step 7 \n === ' Candidates choose between one or more offers ' - completed in {time.time() - step7_start:.2f} seconds ===")


        # Step 7.8: Analyse Job Offer Surplys
        step78_start = time.time()
        self.track_offers_per_cycle(cycle=cycle)
        self.analyse_job_offer_surplus(cycle)
        self.logger.info(f"Step 78 \n === ' Analysed Job Offer Surplus ' - completed in {time.time() - step78_start:.2f}seconds ===")


        # Step 8: Update workers
        step8_start = time.time()
        for worker in all_workers:
            worker.gain_experience()  # Worker gains one year of experience
            worker.increment_age()    # Worker age increases by one year
            worker.utility = worker.calculate_utility_function(worker.current_wage)  # Update worker utility

        self.batch_log_workers_utility(cycle, all_workers)
        self.logger.info(f"Step 8 \n === ' Update workers' status' - completed in {time.time() - step8_start:.2f} seconds ===")

        # Step 8.5: Update Workers Strategies
        step85_start = time.time()
        for worker in all_workers:
            worker.check_and_lower_expectations() 
        self.logger.info(f"Step 8.5 \n === ' Update workers strategies - completed in {time.time() - step85_start:.2f} seconds ===")

        # Step 9: Save Statistics
        step9_start = time.time()
        if self.statistics:
          self.statistics.track_unemployment_rate(cycle)
        self.logger.info(f"Step 9 \n === 'Saving statistics - completed in {time.time() - step9_start:.2f} seconds ===")
        self.calculate_proportions(cycle)

        
        # Step 10: Save results to CSV
        step10_start = time.time()
        self.save_all_job_ads_to_csv(job_ads, cycle)
        self.export_rejection_records(cycle)
        self.logger.info(f"Step 10 \n ===' Save results ' - completed in {time.time() - step10_start:.2f} seconds ===")


        # Step 12: Update firm level metric
        step12_start = time.time()
        
        for firm in all_firms:
            unfilled_positions = firm.open_positions - len(firm.filled_positions)

            if unfilled_positions > 0 and firm.job_ads:
                 self.logger.debug(f"✅ Firm {firm.name} (ID: {firm.id}) meets criteria - updating metrics.")
                 firm.update_worker_wage(cycle)
                 firm.calculate_labor_costs()
                 firm.calculate_Cobb_Douglas()
                 firm.calculate_revenue(price_per_unit=137.5)
                 firm.update_revenue_growth(growth_rate=firm.growth_rate)
        
                 firm_metrics = firm.calculate_firm_profits()  # ← This returns the dict with all metrics
                 firm_metrics['Year'] = f"Year{cycle}"
                 firms_data.append(firm_metrics)

            else: 
                 self.logger.debug(f"Firm {firm.name} (ID: {firm.id}) SKIPPED metrics update. "
                     f"Posted Jobs: {len(firm.job_ads)}, Unfilled Positions: {unfilled_positions}")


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
        self.save_firm_data_to_csv(firms_data, cycle)
        self.save_worker_data_to_csv(workers_data, cycle)

       
        self.logger.info(f"step 12 \n === ' Update Firms Metrics - Whole Economy' -completed in {time.time() - step12_start:.2f} seconds === ")
        self.logger.info(f"Cycle {cycle} completed.")

        # Step 13: Firms log hiring results
        step13_start = time.time()
        struggling_firms = []
        for firm in all_firms:
           hiring_results = firm.check_hiring_success()
           firm.apply_strategy_changes(hiring_results, current_time=cycle)  # Update strategy based on hiring results
        
        self.update_strategy_evolution(cycle)

        # Track firms struggling for multiple cycles
        if firm.hiring_failures >= 3:
            struggling_firms.append(firm)

        # Log struggling firms
        if struggling_firms:
           self.logger.info("=== Firms Struggling to Hire Over Multiple Cycles ===")
           for firm in struggling_firms:
               self.logger.info(f"Firm {firm.name} (ID: {firm.id}) has {firm.hiring_failures} consecutive hiring failures!")

        self.logger.info(f"Step 13 \n === ' Firms logged hiring results '- Completed in {time.time() - step13_start:.2f} seconds ===")

        self.logger.info(f"📌 Firms That Posted Jobs: {len(firms_that_posted_jobs)}")
        for firm in firms_that_posted_jobs:
            self.logger.info(f"  - {firm.name} (ID: {firm.id}) created {len(firm.job_ads)} job ads.")

        self.logger.info(f"✅ Firms That Hired Workers: {len(firms_that_hired)}")
        for firm, new_hires in firms_that_hired:
           self.logger.info(f"  - {firm.name} (ID: {firm.id}) hired {new_hires} workers.")

        self.logger.info(f"❌ Firms That Did Nothing: {len(firms_that_did_nothing)}")

        for firm in firms_that_did_nothing:
           self.logger.info(f"  - {firm.name} (ID: {firm.id}) took no hiring action.")

        self.logger.info(f"Cycle {cycle} completed.\n")

        # At the end of final cycle, summarise firm strategies
        if cycle == self.total_cycles:
            self.statistics.plot_firm_learning_outcomes(self.firms, output_dir="output")
            # Diagnostic block for Firm L1
            for firm in self.firms:
                if firm.name == "L1":
                    self.logger.info("\n=== DEBUG: WFH Hiring and Vacancy Logs for Firm L1 ===")
 
                    # Print hiring log
                    if hasattr(firm, "wfh_hiring_log"):
                        for wfh, records in firm.wfh_hiring_log.items():
                           for c, value in enumerate(records):
                                self.logger.info(f"Firm L1 - Hiring Log: WFH {wfh} | Cycle {c} | Filled: {value}")
                    else:
                        self.logger.warning("Firm L1 has no wfh_hiring_log!")

                    # Print vacancy log
                    if hasattr(firm, "wfh_vacancy_log"):
                        for wfh, records in firm.wfh_vacancy_log.items():
                            for c, value in enumerate(records):
                             self.logger.info(f"Firm L1 - Vacancy Log: WFH {wfh} | Cycle {c} | Vacancies: {value}")
                    else:
                             self.logger.warning("Firm L1 has no wfh_vacancy_log!")

            self.logger.info("\n=== Final Strategy Snapshot by Firm Size ===\n")
            strategy_summary = {
                'micro': [], 'small': [], 'medium': [], 'large': []
            }

            for firm in self.firms:
                # Categorise firm by name
                if firm.name.startswith('MI'):
                    category = 'micro'
                elif firm.name.startswith('S'):
                    category = 'small'
                elif firm.name.startswith('M'):
                    category = 'medium'
                elif firm.name == 'L1':
                    category = 'large'
                else:
                    continue  # Skip any unknown naming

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
        
        # Uncomment this block to debug worker applications: it will print the list of application per worker per cycle on the terminal 
        
        """
        from itertools import chain

        all_workers = list(chain.from_iterable(firm.workers for firm in self.firms)) + self.unemployed_workers

        # 1) Print out each worker’s dict (will be {} if empty)
        for w in all_workers:
             print(f"Worker {w.id}: sent_applications_to_firms = {w.sent_applications_to_firms}")

        # 2) Or just check if any worker ever sent an application
        any_sent = any(w.sent_applications_to_firms for w in all_workers)
        print("Any applications sent at all?", any_sent)

        # 3) And list those who did send something
        sentters = [w.id for w in all_workers if w.sent_applications_to_firms]
        print("Workers who sent applications:", sentters)
        """

    def update_workers_utility(self):
        for firm in self.firms:
            for worker in firm.workers:
                worker.utility = worker.calculate_utility_function(worker.current_wage)

    def batch_log_workers(self, cycle, workers):

        batch_log_list = []
        for worker in workers:
            worker.log_status(cycle, batch_log_list)

        self.csv_logger(batch_log_list)
        self.logger.info(f"Cycle {cycle}: Logged {len(workers)} workers in batch mode")

    def batch_log_workers_utility(self, cycle, workers):
        """
        Logs worker utility information efficiently for a batch of workers.
        Reduces I/O overhead by writing once per cycle.
        """
        log_data = []
        for worker in workers:
            log_entry={
                "Cycle": cycle,
                "Worker ID": worker.id,
                "Utility": worker.utility
            }
            log_data.append(log_entry)

        # Efficient batch logging
        self.logger.info(f"Batch logging utilities for {len(workers)} workers in Cycle {cycle}.")


    def print_workers_utility(self):
        for firm in self.firms:
            for worker in firm.workers:
                print(f"Worker {worker.id} has utility {worker.utility}")

    def save_firm_data_to_csv(self, firms_data, cycle):
        """
        Save firms data to a CSV file.
        """
        base_path = os.path.join(os.getcwd(), "output")
        output_filename = f"firms_data_cycle_{cycle}.csv"
        filepath = os.path.join(base_path, output_filename)

        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, mode='w', newline='') as file:
            fieldnames = ["Year", "Firm Name", "Capital", "Revenue", "Labor Costs", "Other Costs", "Surplus", "Surplus Per Worker", "WFH Offer", "Average Wage Per Worker"]
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(firms_data)
        self.logger.info(f"\nFirm data saved to {filepath}")

    def save_worker_data_to_csv(self, workers_data, cycle):
        """
        Save workers data to a CSV file.
        """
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
        # Save all job advertisements to a CSV file

        base_path = os.path.join(os.getcwd(), "output")
        output_filename = f"job_ads_all_firms_cycle_{cycle}.csv"
        filepath = os.path.join(base_path, output_filename)

        try:
            if not os.path.exists(filepath):
                os.makedirs(base_path, exist_ok=True)
        except Exception as e:
            print("Error creating directory {base_path}: {e}")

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

    def create_firm(self, name, capital, num_workers, experience_distribution, WFH_offer, Economy = None):
        """
        Creates a firm with the specified attributes and allocates workers.
        """
        firm_id = len(self.firms)
        firm = Firm(firm_id=firm_id, name=name, capital=capital, productivity=1, WFH_offer=WFH_offer, Economy = self)

        workers = []
        categories = list(experience_distribution.keys())
        probabilities = [experience_distribution[cat] for cat in categories]
        cumulative_probabilities = [sum(probabilities[:i+1]) for i in range(len(probabilities))]
        wfh_levels = [0, 0.35, 0.75, 1]
        beta_sample = np.random.beta(a=5, b=2) #Distribution skewed towards fully working from home (1)
        WFH_preference = min(wfh_levels, key=lambda x: abs(x - beta_sample))


        for worker_id_counter in range(1, num_workers + 1):
            rand = random.random()
            # Determine the experience category based on the random number
            for idx, cum_prob in enumerate(cumulative_probabilities):
                if rand <= cum_prob:
                    category = categories[idx]
                    break
            else:
                category = categories[-1]  # Fallback to the last category if not matched

            if category == 'Junior':
                experience_level = random.randint(1, 4)
                wage = random.randint(20000, 35000)
            elif category == 'Mid-level':
                experience_level = random.randint(5, 9)
                wage = random.randint(25000, 55000)
            elif category == 'Experienced':
                experience_level = random.randint(10, 20)
                wage = random.randint(50000, 65000)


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
        self.firms_dict[firm.id] = firm  # Add to dictionary for fast lookup

        self.logger.debug(f"Appending firm {firm.name} with {len(firm.workers)} worker and WFH Offer: {firm.WFH_offer}")


    def create_large_firm(self):
        experience_distribution = {'Junior': 0.20, 'Mid-level': 0.60, 'Experienced': 0.20}
        wfh_levels = [0, 0.35, 0.75, 1]
        num_firms = 1

        for i in range(num_firms):
            beta_sample = np.random.beta(a=2, b=5)  # Skewed toward in-office
            WFH_offer = min(wfh_levels, key=lambda x: abs(x - beta_sample))  
            
            self.create_firm(
                name= f'L{i + 1}', 
                capital=337_000_000, 
                num_workers=850, 
                experience_distribution=experience_distribution, 
                WFH_offer=WFH_offer
                )
            
    def create_medium_firms(self):
        experience_distribution = {'Junior': 0.10, 'Mid-level': 0.40, 'Experienced': 0.50}
        total_employees = 0
        max_total_employees = 579
        num_firms = 6
        min_workers = 50
        max_workers = 249
        wfh_levels = [0, 0.35, 0.75, 1]
    

        for i in range(num_firms):
            beta_sample = np.random.beta(a=2, b=5)
            WFH_offer = min([0, 0.35, 0.75, 1], key=lambda x: abs(x - beta_sample))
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
        wfh_levels = [0, 0.35, 0.75, 1]


        for i in range(num_firms):
            beta_sample = np.random.beta(a=2, b=5)
            WFH_offer = min([0, 0.35, 0.75, 1], key=lambda x: abs(x - beta_sample))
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
        """
        Calculates and prints the total number of workers who received at least one offer in a given cycle.

        Args:
        economy (Economy): The economy object containing firms and workers.
        cycle (int): The current cycle number.
        """
        unique_workers = self.workers_with_offers

        total_workers_with_offers = len(unique_workers)
        total_offers_made = self.total_offers_made  # also maintained at the instance level

        self.logger.info(f"Cycle {cycle}: Workers who received at least one offer: {total_workers_with_offers}")
        self.logger.info(f"Cycle {cycle}: Total offers made: {total_offers_made}")

        # Reset for next cycle
        self.total_offers_made = 0
        self.workers_with_offers = set()

    def calculate_total_employed(self):
        """
        Calculate the total number of employed workers across all firms.
        """
        total_employed = sum(len(firm.workers) for firm in self.firms)
        return total_employed

    def calculate_total_unemployed(self):
        """
        Calculate the total number of unemployed workers.
        """
        if not hasattr(self, 'unemployed_workers') or len(self.unemployed_workers) == 0:
            print("No unemployed workers created yet.")
            return
        total_unemployed = len(self.unemployed_workers)

        self.logger.info(f"The total number of unemployed workers in this is cycle is {total_unemployed}")

    def calculate_proportions (self, cycle=None):
        """
        Count Junior/Mid/Senior among all employed, print a summary
        (including cycle number if provided), and return the share dict.
        """
        total = self.calculate_total_employed()

        counts = {'Junior': 0, 'Mid-level': 0, 'Experienced': 0}
        for firm in self.firms:
            for w in firm.workers:
                level = self.get_position_level(w.experience)
                counts[level] += 1

        # 3. compute shares
        if total == 0:
            shares = {k: 0.0 for k in counts}
        else:
            shares = {k: counts[k] / total for k in counts}

        # 4. print summary
        prefix = f"After cycle {cycle}: " if cycle is not None else ""
        summary = (
            f"{prefix}Total Employed = {total}  |  "
            f"Juniors = {counts['Junior']} ({shares['Junior']:.1%})  |  "
            f"Mids    = {counts['Mid-level']}    ({shares['Mid-level']:.1%})  |  "
            f"Experienced= {counts['Experienced']} ({shares['Experienced']:.1%})"
        )
        print(summary)


        if cycle is not None:
            entry = {
                    'cycle': cycle,
                     **counts,
                     'J_share': shares['Junior'],
                     'M_share': shares['Mid-level'],
                     'S_share': shares['Experienced'],
                     }
            self.history.append(entry)

        return shares

    def plot_proportions(self, filename="proportions_plot.png"):
        """
        Plot Junior/Mid/Senior shares over cycles and save to `filename`.
        """
        cycles = [e['cycle'] for e in self.history]
        j = [e['J_share'] for e in self.history]
        m = [e['M_share'] for e in self.history]
        s = [e['S_share'] for e in self.history]

        plt.figure()
        plt.plot(cycles, j, marker='o', label='Junior')
        plt.plot(cycles, m, marker='o', label='Mid-level')
        plt.plot(cycles, s, marker='o', label='Experienced')
        plt.xlabel('Cycle')
        plt.ylabel('Proportion')
        plt.title('Experience-level Shares Over Time')
        plt.legend()
        plt.tight_layout()
        plt.savefig(filename)
        plt.close()
        self.logger.info(f"Saved proportion plot to {filename}")


    def create_unemployed_force(self, unemployment_rate=0.045, graduate_ratio=0.6):
        """
        Create a pool of unemployed workers, including recent graduates and experienced workers.
        """
        total_employed = self.calculate_total_employed()
        num_unemployed = int(total_employed * unemployment_rate)
        self.unemployed_workers = []
        wfh_levels = [0, 0.35, 0.75, 1]

        num_graduates = int(num_unemployed * graduate_ratio)
        num_experienced = num_unemployed - num_graduates

        # Create recent graduates
        for i in range(num_graduates):
            beta_sample = np.random.beta(a=2, b=5)
            WFH_preference = min(wfh_levels, key=lambda x: abs(x - beta_sample))
            worker = WorkerAgent(
                agent_id=f"Unemployed_Grad_{i+1}",
                age=random.randint(21, 25),
                experience=1,
                WFH_preference = WFH_preference, 
                current_firm=None,
                Economy=self,  # Pass the Economy instance
            )
            self.unemployed_workers.append(worker)

        # Create experienced unemployed workers
        for i in range(num_experienced):
            beta_sample = np.random.beta(a=2, b=5)
            WFH_preference = min(wfh_levels, key=lambda x: abs(x - beta_sample))
            worker = WorkerAgent(
                agent_id=f"Unemployed_Exp_{i+1}",
                age=random.randint(26, 60),
                experience=random.randint(2, 20),
                WFH_preference= WFH_preference,
                current_firm=None,
                Economy=self,  # Pass the Economy instance
            )
            self.unemployed_workers.append(worker)

        self.logger.info(f"Created {num_unemployed} unemployed workers: {num_graduates} graduates and {num_experienced} experienced.")
        


    def print_unemployed_workers(self):
        """
        Prints the details of all unemployed workers.
        """
        if not hasattr(self, 'unemployed_workers') or len(self.unemployed_workers) == 0:
            print("No unemployed workers created yet.")
            return

        print("Unemployed Workers:")
        for worker in self.unemployed_workers:
            print(f"ID: {worker.id}, Age: {worker.age}, Experience: {worker.experience}")

    def save_unemployed_workers_to_csv(self, cycle):
        """
        Save unemployed workers data to a CSV file.
        """
        if not hasattr(self, 'unemployed_workers') or len(self.unemployed_workers) == 0:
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
        wfh_levels = [0, 0.35, 0.75, 1]


        l = [min_workers] * num_firms
        u = [max_workers] * num_firms
        R = total_employees - sum(l)  # 511 - 164 = 347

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
            beta_sample = np.random.beta(a=2, b=5)
            WFH_offer = min([0, 0.35, 0.75, 1], key=lambda x: abs(x - beta_sample))
            self.create_firm(
                name=f'MI{i + 1}',
                capital=360_000,
                WFH_offer=WFH_offer,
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
        """
        Tracks job offers for a specific cycle and stores them in a history dictionary.

        Args:
            firms (list): List of all firm objects.
            workers (list): List of all worker objects.
            cycle (int): The current simulation cycle.
        """
        if cycle not in self.offer_history:
            self.offer_history[cycle] = {"offers_sent": [], "offers_accepted": [], "offers_rejected": []}

        all_workers = [worker for firm in self.firms for worker in firm.workers] + self.unemployed_workers

        for firm in self.firms:
            for offer in firm.offers_made:  # Ensure `offer` is correctly initialized
                worker = offer.worker if hasattr(offer, 'worker') else None
                worker_id = worker.id if worker else "Unknown"
                firm_id = firm.id
                wage = offer.wage if hasattr(offer, 'wage') else "N/A"

                # Check if the worker exists in our list of all workers
                matched_worker = next((w for w in all_workers if w.id == worker_id), None)
                status = "Accepted" if matched_worker and matched_worker.is_employed else "Rejected"

                offer_record = {
                     "cycle": cycle,
                     "firm_id": firm_id,
                     "worker_id": worker_id,
                     "wage": wage,
                     "status": status
                }
                self.offer_history[cycle]["offers_sent"].append(offer_record)

        # Log offer summary
        self.logger.info(f"Cycle {cycle}: {len(self.offer_history)} job offers tracked.")

        return self.offer_history

    def inspect_offers_after_simulation(self, cycle_number):
        """
        Retrieves and summarizes job offers from a specific cycle after the simulation.

        Args:
            cycle_number (int): The cycle number to analyze.

        Returns:
            dict: A summary of the job offers for the given cycle.

        Usage example:
        data_cycle_1 = economy.inspect_offers_after_simulation(cycle_number=1)

        """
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


    @staticmethod
    def find_worker(economy):
        """
        Static method to search for a worker by their ID in the unemployed workers list or among firms.
        The user is prompted to enter the target worker ID.

        Usage example:
        Economy.find_worker(economy)
        The method will prompt the user to enter the target worker ID.
        """
        target_worker_id = input("Enter the Worker ID to search for: ").strip()

        # Search in the economy's unemployed workers
        worker_found = next((worker for worker in economy.unemployed_workers if worker.id == target_worker_id), None)

        if worker_found:
            print(f"Worker {target_worker_id} found in the unemployed workers list:")
            print(f"ID: {worker_found.id}, Age: {worker_found.age}, Experience: {worker_found.experience}, "
                  f"Current Wage: £{worker_found.current_wage}, Utility: {worker_found.utility}, "
                  f"Employed: {worker_found.is_employed}, WFH Preference: {worker_found.WFH_preference}")
        else:
            # If not found in unemployed workers, search all workers in all firms
            worker_found = None
            for firm in economy.firms:
                worker_found = next((worker for worker in firm.workers if worker.id == target_worker_id), None)
                if worker_found:
                    print(f"Worker {target_worker_id} found in Firm {firm.name}:")
                    print(f"ID: {worker_found.id}, Age: {worker_found.age}, Experience: {worker_found.experience}, "
                          f"Current Wage: £{worker_found.current_wage}, Utility: {worker_found.utility}, "
                          f"Employed: {worker_found.is_employed}, WFH Preference: {worker_found.WFH_preference}")
                    break

            if not worker_found:
                print(f"Worker {target_worker_id} not found in unemployed workers or any firm.")



    @staticmethod
    def retrieve_logs():
        """
        Static method to retrieve and display log file contents.
        The user is prompted to enter the log file name to view.

        Usage example:

        Economy.retrieve_logs()
        The user will be prompted to enter the log file name.
        """
        base_path = os.path.join(os.getcwd(), "output")

        log_filename = input("Enter the log file name (e.g., 'economy.txt', 'firm_L1.txt', 'worker_001.txt'): ").strip()
        file_path = os.path.join(base_path, log_filename)

        if not os.path.exists(file_path):
            print(f"Error: The file '{log_filename}' does not exist.")
            return

        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()
                print("\n=== Log File Content ===\n")
                print(content)
        except Exception as e:
            print(f"Error reading the file: {e}")
 
    def export_rejection_records(self, cycle):
        """
         Export all rejection records from all workers to a CSV file.
        """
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

        print(f"\n Rejection records saved to {filepath}")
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



   