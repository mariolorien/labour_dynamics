import numpy as np
import pandas as pd
import json
import random
import csv
import math
import os
import copy 
import uuid
import time
from collections import defaultdict
import heapq
import logging
from logging import FileHandler
from loggerslr import initialize_logger, initialize_data_logger

NAMESPACE_JOB_ID = uuid.UUID("12345678-1234-5678-1234-567812345678")

# Firm Class
class Firm:
    def __init__(self, firm_id, name, productivity, capital, WFH_offer=None, headless= True, Economy = None):
        self.id = firm_id
        self.name = name
        self.capital = capital
        self.productivity = productivity
        self.workers = []
        self.total_experience = 0
        self.l_hours = 0
        self.tfp = 1
        self.revenue = 0
        self.labor_costs = 0
        self.other_costs = 0
        self.wage_per_worker = 0
        self.growth_rate = 0
        self.wage_multiplier = 1.0 # Same for all the firms
        self.initial_wage_multiplier = self.wage_multiplier # Record the initial wage multiplier assigned at the beginning of the simulatio
        self.open_positions = 0  # Number of positions at the beginning of each cycle.
        self.job_ads = []  # List that track jobs advertised in the Job Board class.
        self.job_ads_by_id = {}  # Dictionary to track job ads by ID
        self.job_ads_junior = []  # List to track junior job ads
        self.job_ads_mid = []  # List to track mid-level job ads
        self.job_ads_experienced = []  # List to track experienced job ads
        self.WFH_offer = WFH_offer
        self.wfh_hiring_log = defaultdict(list)
        self.WFH_history = [self.WFH_offer]
        self.initial_WFH_offer = WFH_offer #Record the initial WFH offer assigned at the beginning of the simulation 
        self.job_applications = [] # List to track job applications received from candidates first round
        self.hiring_failures = 0
        self.filled_positions = set() # Set to track filled positions
        self.unfilled_positions = [] # 
        self.last_logged_cycle = None # Last cycle when the firm was logged 
        self.offers_made = []  # List to track the offers made to each applicant on each position
        self.offer_sent = {} # Dictionary to track offers sent per cycle
        self.job_offers = [] # To store made offers if needed
        self.new_job_ads = [] # Redundant list, used for logs. 
        self.total_ads_this_cycle = 0 # Number of job ads created in the current cycle
        self.initial_job_ads = [] # To store initial job ads
        self.application_by_position = defaultdict(list) #same as self.job_applications but ordered. First round applicants
        self.heaps_by_position = defaultdict(list)
        self.level_up_years = []
        self.offer_records = [] # List to store detailed info about each job offere sent 
        self.learning_memory = {
            'wage_multiplier': 1.0,  # Multiplier to adjust wages (e.g., 1.1 increases wages by 10%)
            'WFH_increment': 0,   
            'strategy_performance': {  # Tracks the performance of each strategy
                'strategy_1': {
                    'filled_positions': 0,  # Number of positions filled using this strategy
                    'attempts': 0           # Number of times this strategy was used
                },
                'strategy_2': {
                    'filled_positions': 0,  # Number of positions filled using this strategy
                    'attempts': 0           # Number of times this strategy was used
                },
                'lower_WFH': {
                    'filled_positions': 0,  # Number of positions filled using this strategy
                    'attempts': 0           # Number of times this strategy was used
                },
            },
            'preferred_strategy': None  # Initially undefined; dynamically updated based on performance
        }
        self.Economy = Economy
        self.rejected_applicants = [] # List to track rejected applicants
        self.applicant_counters = defaultdict(int) #tracks number of applicants per position
        
        log_dir = os.path.join(os.getcwd(), "output", "firms")
        log_filename = f'firm_{self.name}_{self.id}.txt'
        self.logger = initialize_logger(
        logger_name=f'Firm_{self.id}',
        log_dir=log_dir,
        log_filename=log_filename
        )
    

    def log_status(self, cycle):
        data = {
            "Cycle": cycle,
            "Firm ID": self.id,
            "Firm Name": self.name,
            "Revenue": self.calculate_revenue(price_per_unit=137.5),
            "Labor Costs": self.calculate_labor_costs(),
            "Surplus": self.calculate_revenue(price_per_unit=137.5) - self.calculate_labor_costs()
        }

        # Log to text, CSV, and JSON

        self.logger.info(f"Firm {self.name} Status: {data}")

    def calculate_total_experience(self):
        return sum(worker.experience for worker in self.workers)

    def receive_job_application(self, application):
        """
        Processes incoming job applications:
        1. Ensures a worker does not apply multiple times to the same position at the same firm.
        2. Stores applications in a structured manner for processing.
        """

        firm_id = application['firm_id']
        position_level = application['position_level']
        worker_id = application['worker_name']
        worker_experience = application['worker_experience']
        worker_age = application['worker_age']

        # Ensure tracking structure exists
        if (firm_id, position_level) not in self.application_by_position:
            self.application_by_position[(firm_id, position_level)] = []

        # Check for duplicate applications AFTER setting up tracking
        existing_worker_ids = {app[2] for app in self.application_by_position[(firm_id, position_level)]}
        if worker_id in existing_worker_ids:
            self.logger.debug(f"Firm {self.name}: Skipping duplicate application from Worker {worker_id} for position {position_level}.")
            return

        # Store application
        self.job_applications.append(application)
        self.application_by_position[(firm_id, position_level)].append(
            (worker_experience, worker_age, worker_id, application)
        )
        self.applicant_counters[position_level] += 1

        self.logger.debug(
            f"Cycle {application.get('cycle', 'Unknown')}: "
            f"Firm {firm_id} | Position Level: {position_level} | "
            f"Appended Worker {worker_id} (Experience: {application['worker_experience']}) to applications_by_position. "
            f"Total applications for this position: {len(self.application_by_position[(firm_id, position_level)])}"
        )

        self.log_applicant_counts()


    def log_applicant_counts(self):
        """
        Logs the number of applicants per position level
        """
        #counts = 0

        if self.applicant_counters:
            counts = ', '.join([f"{level}: {count}" for level, count in self.applicant_counters.items()])
            self.logger.debug(
                f"Firm {self.name} (ID: {self.id}): Total applicants per position - {counts}"
             )
        else:
            self.logger.info(f"Firm {self.name} (ID: {self.id}): No applicants yet.")

    def reset_log_applicant_counter(self):
        """
        Reset the applicant counter for the next cycle.
        """
        self.applicant_counters = defaultdict(int)
        self.logger.info(f"Firm {self.name} (ID: {self.id}): Reset applicant counter for the next cycle.\n")

    def prepare_heaps(self):
        """
        Convert all application lists into heaps for efficient retrieval of top candidates.
        This method is called once before evaluate_applications.
        """
        self.heaps_by_position = {}

        for key, applications in self.application_by_position.items():
            # Transform list into a heap
            # Since we want max by experience, we store (-experience, worker_id, application)
            # We prioritize experience and  younger age as a tie breaker (if both applicants have the same experience). 
            heap = [(-exp, app['worker_age'], id(app), app) for (exp, worker_age, w_id, app) in applications]
            heapq.heapify(heap)
            self.heaps_by_position[key] = heap

    def evaluate_applications(self, cycle):
        """
        Firms evaluate applications by matching them to specific job ads before using heaps.
        - Categorize job applications into 'junior', 'mid-level', and 'experienced'.
        - Match applications to specific job openings.
        - Use heaps to rank applicants for each individual job.
        - Ensure that once a worker is selected (not yet hired), they are no longer available for other jobs.
        """

         # Reset per-cycle offer tracking before any early return.
        # This prevents old offers from previous cycles being counted again.
        self.offers_made = []
        self.job_offers = []

        if not self.job_applications:
            self.logger.debug(f"Firm {self.name}: No applications received. Skipping evaluation.")
            return []

        self.filled_positions = []  # Reset filled jobs for this cycle.

        self.logger.info(f"Firm {self.name}: Evaluating {len(self.job_applications)} job applications.")

        # Step 1: Categorize applications into three experience levels
        applications_by_level = {'junior': [], 'mid-level': [], 'experienced': []}

        for application in self.job_applications:
            position_level = application['position_level']
            applications_by_level[position_level].append(application)

        # Step 2: Group job openings by level
        job_ads_by_level = {
            'junior': self.job_ads_junior[:],  
            'mid-level': self.job_ads_mid[:],  
            'experienced': self.job_ads_experienced[:]
        }

        unmatched_jobs = {  
            'junior': set(),
            'mid-level': set(),   
            'experienced': set()
        }
        
        for level in job_ads_by_level:
            for job in job_ads_by_level[level]:
                unmatched_jobs[level].add(job['job_id'])

        self.logger.debug(f"Firm {self.name}: Job IDs stored in unmatched_jobs - {unmatched_jobs}")

        # Step 3: Match applicants to specific job openings
        job_applicants_map = defaultdict(list)

        for level in ['junior', 'mid-level', 'experienced']:
            if level not in unmatched_jobs:
              self.logger.warning(f"Firm {self.name}: Level {level} missing from unmatched_jobs!")
              continue
        
            for application in applications_by_level[level]:
               job_id = application.get('application_id', None)  # ✅ Use .get() to prevent crashes

               # Debug: Log job_id before checking
               self.logger.debug(f"Firm {self.name}: Processing application. Found job_id: {job_id}")

               # Skip processing if job_id is missing
               if job_id is None:
                   self.logger.debug(f"Firm {self.name}: Application received with MISSING job_id! Skipping this application.")
                   continue  # Skip this application

                # Ensure the job exists before modifying unmatched_jobs
               if job_id in unmatched_jobs[level]:
                   unmatched_jobs[level].remove(job_id)
                   job_applicants_map[job_id].append(application)
               
                   self.logger.debug(f"Firm {self.name}: Matched job {job_id} with applicants.")

        # Step 4: Process each job opening separately using heaps
      
        hired_workers = set()  # Track already hired workers to prevent multiple job offers

        for level in ['junior', 'mid-level', 'experienced']:
            if level not in job_ads_by_level or not job_ads_by_level[level]:
              self.logger.debug(f"Firm {self.name}: No job ads available for {level}. Skipping.")
              continue 
        
            for job in job_ads_by_level[level]:
              job_id = job['job_id']
              applicants = job_applicants_map.get(job_id, [])

              # Ensure applicants is always a list
              if not isinstance(applicants, list):
                self.logger.warning(f"Unexpected data format for job {job_id}. Resetting applicants to empty list.")
                applicants = []  

              if not applicants:
                self.logger.debug(f"Firm {self.name}: Job {job_id} ({level}) received NO applications.")
                continue  # No applicants for this job, skip to the next

               # DEBUG: Log applicants per job
              self.logger.debug(f"Firm {self.name}: Job {job_id} ({level}) has {len(applicants)} applicants.")
              self.logger.debug(f"Firm {self.name}: Number of jobs with applicants: {len(job_applicants_map.keys())}")


              # Use a heap to rank candidates for this specific job
              heap = []
              for application in applicants:
                 worker_id = application['worker_name']
                 experience = application['worker_experience']
                 worker_age = application['worker_age']
                 application['job_id'] = job_id
                
                 # Only consider applicants who haven't been hired
                 if worker_id not in hired_workers:
                    heapq.heappush(heap, (-experience, worker_age, worker_id, application))  # Max heap (highest experience first)

              # DEBUG: Log heap size before popping
              self.logger.debug(f"Firm {self.name}: Heap size for job {job_id} before selecting candidate: {len(heap)}")

              # FIX: Skip empty heaps
              if not heap:
                 self.logger.warning(f"Firm {self.name}: Heap is empty for job {job_id}. No offer sent.")
                 continue

              #  Process multiple job openings properly
              positions_available = 1
              while heap and positions_available > 0:
                 best_experience, best_worker_age,  best_worker_id, best_application = heapq.heappop(heap)
            
                 # Ensure the worker is not already hired
                 if best_worker_id in hired_workers:
                    continue  

                 # Mark worker as hired (so they can't be hired again)
                 hired_workers.add(best_worker_id)
                
                 self.offer_records.append({
                    'worker_id': best_worker_id,
                    'experience': -best_experience, 
                    'age': best_worker_age,# Convert back to positive value
                    'job_id': job_id,
                    'cycle': cycle,
                    'wage': best_application['salary'],
                    'WFH_offer': best_application['WFH_intensity'],
                    'position_level': level,
                    'firm_id': self.id,
                    'firm_name': self.name,
                    'application_id': best_application['application_id']
                })
                 
                 best_application['job_id'] = job_id
                 best_application['position_level'] = level     
                 
                 self.offers_made.append(best_application['worker'])  # Track offers made

                 #  Send the job offer
                 self.send_job_offer(applicant=best_application, cycle=cycle)
                 self.logger.debug(f"Firm {self.name}: Sent offer to {best_worker_id} for job {job_id} ({level}). Experience: {-best_experience}")

                 #  Remove this job from job_applicants_map after filling the position
                 
                 positions_available -=1

              if positions_available == 0:
                    del job_applicants_map[job_id]
                 

        # Log final offer count
        self.logger.info(f"Firm {self.name}: Sent {len(self.offers_made)} total job offers. Waiting for responses.")

        self.job_offers.extend(self.offers_made)
        return self.offers_made, self.offer_records


    def reject_remaining_applicants(self, cycle):
        """
        Reject all remaining candidates in the heaps. They didn't receive an offer
        in the top-only evaluation. This method logs the rejections.
        """
        if not self.job_applications:
           return

        for job in self.job_applications:
            position_level = job['position_level']
            key = (self.id, position_level)
            heap = self.heaps_by_position.get(key, [])

            # Pop everyone that's left in this position-level heap
            while heap:
                neg_exp,  worker_age, app_id, rejected_app = heapq.heappop(heap)
                rejected_worker = rejected_app['worker']

                # Notify the worker of rejection
                rejected_worker.rejected_application(
                    job_id = rejected_app['application_id'],
                    firm_id = self.id, 
                    position_level = rejected_app['position_level'],
                    cycle = cycle
                )

                self.logger.debug(
                    f"Cycle {cycle}: Firm {self.name}: Rejected Worker {rejected_app['worker_name']} "
                    f"for position {position_level}\n"
                )

    def send_job_offer(self, applicant, cycle):
        """
        Send a job offer to the best applicant.
        """
        job_offer = {
            'firm_id': self.id,
            'firm_name': self.name,
            'position_level': applicant['position_level'],
            'wage': applicant['salary'],
            'WFH_intensity': self.WFH_offer, 
            'job_id': applicant['job_id'],
            'cycle': cycle,
            'worker': applicant['worker'],
            'worker_age': applicant['worker_age']
        }

        # Increment the toal offers counter in the Economy
        if self.Economy:
            self.Economy.total_offers_made += 1
             #Add the Worker ID to the set of workers with offers
            self.Economy.workers_with_offers.add(applicant['worker'])

        self.logger.info(f"Cycle {cycle}: Firm {self.name}: Sent job offer to Worker {applicant['worker'].id} "
                     f"for position {applicant['position_level']} with salary {applicant['salary']}.")

        applicant['worker'].receive_job_offer(job_offer)

    def update_worker_utility(self):
        """
        Update worker utility based on their current wage and WFH preference.
        """
        for worker in self.workers:
            worker.utility = worker.calculate_utility_function(worker.current_wage)
            self.logger.info(f"Firm {self.name}: Worker {worker.id} utility updated to {worker.utility}\n")

    def calculate_l_hours(self):
        num_workers = len(self.workers)
        return num_workers * 35 * 46

    def calculate_Cobb_Douglas(self):
        self.total_experience = self.calculate_total_experience()
        self.l_hours = self.calculate_l_hours()
        self.productivity = round(
            self.tfp * (self.l_hours ** 0.3) *
            (self.capital ** 0.3) *
            (self.total_experience ** 0.4), 2
        )
        return self.productivity

    def calculate_revenue(self, price_per_unit):
        """
        Calculate the firm's revenue based on its productivity and price per unit.
        """
        self.revenue = self.productivity * price_per_unit
        return self.revenue

    def update_revenue_growth(self, growth_rate):
        """
        Update the firm's revenue after a new growth rate.
        """
        self.growth_rate = growth_rate
        self.revenue = self.revenue * (1 + self.growth_rate)


    def update_worker_wage(self, cycle):
        """
       Updates the wages of employed workers when they move to a new experience category.
       Wages are set to the minimum for the new category.
       """
        for worker in self.workers:
          # Skip wage updates for unemployed workers
           if not worker.is_employed:
               continue

           # Determine the appropriate wage range based on experience
           if worker.experience < 4:  # Junior
               min_wage, next_level_experience = 27000, 4
           elif 4 <= worker.experience <= 9:  # Mid-level
               min_wage, next_level_experience = 38000, 10
           else:  # Experienced
                min_wage, next_level_experience = 47000, float('inf')  # No further level up

           # Check if the worker has transitioned to a new category
           if worker.experience == next_level_experience:
               # Update wage to the minimum for the new category
               worker.current_wage = min_wage
               self.logger.info(
                   f"Cycle {cycle}: Worker {worker.id} (Experience: {worker.experience} years): "
                   f"Promoted to new category. Wage updated to £{worker.current_wage}."
               )
        return self.workers


    def calculate_and_create_job_ads(self, growth_rate=None, current_time=None):
        """
        Calculate job ads for workforce growth, but only if all previous positions have been filled. 
        Different rates of growth for different firm size.
        This is to reflect that, on average, smaller firms are more elastic and may have rapid growth rates compared to large ones.
        Large firms, instead tend to grow more steadily (they may have already a more significant market share)
        Regardless, the range of growth is the average industry growth as reported by the ONS

        Smaller firms hire only 50 % of the time.
        This is implemented to reflect potential low margins and caution when making hiring decision.
        """

        self.job_ads = [ad for ad in self.job_ads if ad['job_id'] not in self.filled_positions]

        current_workers= len(self.workers)
        retired_workers = sum(1 for worker in self.workers if worker.is_retired())

        self.unfilled_positions = len(self.job_ads)

        if self.unfilled_positions >0:
            self.logger.info(f"firm {self.name}: Carrying over {self.unfilled_positions} unfilled positions")
            additional_workers = self.unfilled_positions
            
        else:
            # All previous positions have been filled, calculate new hires based on growth 
            if growth_rate is None:
                 if current_workers < 5:
                      growth_rate = random.uniform(0.09, 0.15)   
                 elif current_workers < 10:
                      growth_rate = random.uniform(0.07, 0.12)
                 else:
                      growth_rate = random.uniform(0.05, 0.08)

            additional_workers = max(1, int(current_workers * growth_rate)) + retired_workers

            #For micro firms, add a probability of creating ads based on business dynamic
            if current_workers < 10:
                 hiring_probability = random.uniform(0, 1)
                 if hiring_probability < 0.5 +(0.1 * self.hiring_failures):  # Only hire 50% of the time for micro firms but slightly increaseing over time
                    additional_workers = 0

        if not isinstance(self.open_positions, int):
            self.open_positions = 0
            
        self.open_positions = additional_workers
        self.logger.info(f"Firm {self.name}: Current Workers: {current_workers}, Additional Workers: {additional_workers}\n")

        new_job_ads= []
        """
        This line above ensures that only unfilled jobs are carried over and
        that new job ads are created correctly.
        """
        if self.unfilled_positions == 0: 
            for _ in range(additional_workers):
                # Randomly decide the position level
                position_level = random.choice(['junior', 'mid-level', 'experienced'])

                # Assign salary range based on position level
                if position_level == 'junior':
                  salary = random.randint(27000, 30000)
                elif position_level == 'mid-level':
                  salary = random.randint(38000, 45000)
                else:  # experienced
                  salary = random.randint(47000, 55000)


                # Apply previously stored strategy adjustments
                adjusted_salary = int(salary * self.wage_multiplier)
                adjusted_WFH_offer = self.WFH_offer  # Use updated WFH offer from last cycle

                # Deterministic job.id generation 
                name_string = f"{self.id}-{current_time}-{position_level}-{len(self.job_ads)}"
                job_uuid = uuid.uuid5(NAMESPACE_JOB_ID, name_string)


                job_ad = {
                   'firm_id': self.id,
                   'firm_name': self.name,
                   'position_level': position_level,
                   'job_id': f"{str(job_uuid)[:8]}_{current_time}",
                   'wage': adjusted_salary,
                   'WFH_offer': adjusted_WFH_offer,
                   'cycle': current_time,
                   'WFH_intensity': adjusted_WFH_offer
                }
                new_job_ads.append(job_ad)
            
                #  Store job ads correctly based on experience level
                if position_level == 'junior':
                     self.job_ads_junior.append(job_ad)
                elif position_level == 'mid-level':
                     self.job_ads_mid.append(job_ad)
                else:
                     self.job_ads_experienced.append(job_ad)

                #  Track WFH-specific vacancy (initialise if needed)
                if not hasattr(self, 'wfh_vacancy_log'):
                    self.wfh_vacancy_log = defaultdict(list)

                wfh_bucket = min([0.0, 0.35, 0.75, 1.0], key=lambda x: abs(x - adjusted_WFH_offer))

                # Ensure list is long enough to append per cycle
                if len(self.wfh_vacancy_log[wfh_bucket]) <= current_time:
                    self.wfh_vacancy_log[wfh_bucket].extend([0] * (current_time - len(self.wfh_vacancy_log[wfh_bucket]) + 1))
                self.wfh_vacancy_log[wfh_bucket][current_time] += 1

                # DEBUG
                self.logger.debug(f"[DEBUG] Firm {self.name} recorded {self.open_positions} vacancies at WFH {self.WFH_offer} for cycle {current_time}")


        self.job_ads.extend(new_job_ads)

        self.total_ads_this_cycle = len(new_job_ads)


        self.logger.info(f"Firm {self.name}: Created {len(new_job_ads)}  New Job Ads.\n")
        self.initial_job_ads = copy.deepcopy(self.job_ads[:])

        self.new_job_ads = new_job_ads

        return self.job_ads, self.new_job_ads
    
    def remove_filled_job_ad(self, job_id):
        """
        Remove a filled job ad from all relevant job ad lists.
        """
        before = len(self.job_ads)
        self.job_ads = [job for job in self.job_ads if job['job_id'] != job_id]
        self.job_ads_junior = [job for job in self.job_ads_junior if job['job_id'] != job_id]
        self.job_ads_mid = [job for job in self.job_ads_mid if job['job_id'] != job_id]
        self.job_ads_experienced = [job for job in self.job_ads_experienced if job['job_id'] != job_id]
    
        after = len(self.job_ads)
        if before != after:
             self.logger.debug(f"Firm {self.name}: Removed filled job ad with ID {job_id}.\n")
        else:
             self.logger.warning(f"Firm {self.name}: Job ID {job_id} not found in any job ad lists.\n")

    def apply_strategy_changes(self, hiring_results=None, current_time=None):
        """
        Adjust firm hiring strategy based on hiring success.
        If too many positions remain unfilled, adjust wage or WFH offer.
        These changes will affect job ads in the next cycle.
        Strategy performance is tracked to inform future decisions.
        """
        if hiring_results is None:
            self.logger.info(f"Firm {self.name}: No hiring results provided. Skipping strategy changes.")
            return

        unfilled_positions = hiring_results["unfilled_positions"]
        filled_positions = hiring_results["filled_positions"]

        if not hasattr(self, 'wfh_hiring_log'):
            self.wfh_hiring_log = defaultdict(list)

        WFH_levels = [0.0, 0.35, 0.75, 1.0]
        current_wfh = min(WFH_levels, key=lambda x: abs(x - self.WFH_offer))

        #  Log filled positions aligned with cycle (index = current_time)
        if len(self.wfh_hiring_log[current_wfh]) <= current_time:
            self.wfh_hiring_log[current_wfh].extend([0] * (current_time - len(self.wfh_hiring_log[current_wfh]) + 1))
        
        # DEBUG
        self.logger.info(f"[DEBUG] Firm {self.name} logged {filled_positions} filled out of {self.open_positions} at WFH {current_wfh} for cycle {current_time}") 
        
        self.wfh_hiring_log[current_wfh].append(filled_positions)

        if unfilled_positions > 0:
            self.logger.info(f"Firm {self.name} is adjusting strategy due to {unfilled_positions} unfilled positions.")

            # Force exploration of all strategies at least once for Micro firms
            strategy_perf = self.learning_memory['strategy_performance']

            if self.name.startswith("MI"):  # Micro firms only
                untried_strategies = [s for s in strategy_perf if strategy_perf[s]['attempts'] == 0]
                if untried_strategies:
                    strategy = random.choice(untried_strategies)
                    self.logger.info(f"Firm {self.name}: Forcing trial of untested strategy: {strategy}")
                else:
                    strategy = self.choose_best_strategy()
            else:
                strategy = self.choose_best_strategy()

            self.learning_memory['strategy_performance'][strategy]['attempts'] += 1
            self.learning_memory['strategy_performance'][strategy]['filled_positions'] += filled_positions

            if strategy == 'strategy_1':
                # Wage strategy: Apply conditional growth
                if self.wage_multiplier > 2.0:
                     wage_increase_factor = 1.01  # Small 1% growth if already high
                else:
                     wage_increase_factor = 1.05  # Normal 5% growth if moderate
                     self.wage_multiplier *= wage_increase_factor
                     self.logger.info(f"Firm {self.name} increased wages. New multiplier: {self.wage_multiplier:.2f}")

            elif strategy == 'strategy_2':
                # Increase WFH
                current_level = min(WFH_levels, key=lambda x: abs(x - self.WFH_offer))
                current_index = WFH_levels.index(current_level)

                if current_index < len(WFH_levels) - 1:
                     self.WFH_offer = WFH_levels[current_index + 1]
                     self.logger.info(f"Firm {self.name} improved WFH offer (+1 level). New WFH intensity: {self.WFH_offer:.2f}")
                else:
                     self.logger.info(f"Firm {self.name}: WFH offer already at maximum. No further increase.")
                   
            
            elif strategy == 'lower_WFH':
               # Decrease WFH
                current_level = min(WFH_levels, key=lambda x: abs(x - self.WFH_offer))
                current_index = WFH_levels.index(current_level)

                if current_index > 0:
                     self.WFH_offer = WFH_levels[current_index - 1]
                     self.logger.info(f"Firm {self.name} reduced WFH offer (-1 level). New WFH intensity: {self.WFH_offer:.2f}")
                else:
                     self.logger.info(f"Firm {self.name}: WFH offer already at minimum. No further decrease.")

            if self.WFH_offer == 1.0 and not hasattr(self, 'full_wfh_penalized'):
                 self.productivity *= 0.95  # Apply 5% productivity reduction
                 self.full_wfh_penalized = True
                 self.logger.info(f"Firm {self.name} suffers 5% productivity penalty due to reaching full WFH. New productivity: {self.productivity:.2f}")
 
            # Evaluate which strategy has better performance so far
            perf_1 = self.learning_memory['strategy_performance']['strategy_1']
            perf_2 = self.learning_memory['strategy_performance']['strategy_2']
            perf_3 = self.learning_memory['strategy_performance']['lower_WFH']

        
            # Strategy success rates
            avg_1 = strategy_perf['strategy_1']['filled_positions'] / strategy_perf['strategy_1']['attempts'] if strategy_perf['strategy_1']['attempts'] > 0 else 0
            avg_2 = strategy_perf['strategy_2']['filled_positions'] / strategy_perf['strategy_2']['attempts'] if strategy_perf['strategy_2']['attempts'] > 0 else 0
            avg_3 = strategy_perf['lower_WFH']['filled_positions'] / strategy_perf['lower_WFH']['attempts'] if strategy_perf['lower_WFH']['attempts'] > 0 else 0

            # Determine best average(s)
            best_avg = max(avg_1, avg_2, avg_3)
            best_strategies = []
            if avg_1 == best_avg:
                 best_strategies.append('strategy_1')
            if avg_2 == best_avg:
                 best_strategies.append('strategy_2')
            if avg_3 == best_avg:
                  best_strategies.append('lower_WFH')

            # Randomly break ties
            if best_avg > 0 and best_strategies:
                 chosen = random.choice(best_strategies)
                 self.learning_memory['preferred_strategy'] = chosen
                 self.logger.info(f"Firm {self.name}: Tied best strategies — randomly selected {chosen}")
            elif best_avg == 0 and best_strategies:
                 # All tried strategies failed, but at least one was attempted — still pick from among them
                 chosen = random.choice(best_strategies)
                 self.learning_memory['preferred_strategy'] = chosen
                 self.logger.info(f"Firm {self.name}: All strategies failed — still assigning one: {chosen}")
            else:
                  # No strategies have been attempted at all — pick any to proceed
                 fallback = random.choice(['strategy_1', 'strategy_2', 'lower_WFH'])
                 self.learning_memory['preferred_strategy'] = fallback
                 self.logger.info(f"Firm {self.name}: No strategy attempts logged — assigning fallback: {fallback}")

 
            self.logger.info(
                 f"Firm {self.name}: Strategy performance - "
                 f"Strategy 1 (Wage) avg: {avg_1:.2f}, "
                 f"Strategy 2 (Increase WFH) avg: {avg_2:.2f}, "
                 f"Strategy 3 (Decrease WFH) avg: {avg_3:.2f}, "
                 f"Preferred: {self.learning_memory['preferred_strategy']}"
            )

            self.WFH_history.append(self.WFH_offer)
            self.logger.debug(f"Firm {self.name}: Updated WFH history: {self.WFH_history}")
        else:
            self.logger.info(f"Firm {self.name}: No strategy changes needed as all positions were filled.")


    def check_hiring_success(self, current_time = None):
        """
        Checks how many of the firm's job positions were successfully filled.
        Logs the number of filled and unfilled positions.
        """

        # Count original job ads published this cycle
        if not hasattr(self, "initial_job_ads"):
           self.initial_job_ads = []

        total_positions = len(self.initial_job_ads)
        filled_job_ids = set(self.filled_positions)
        filled_count = sum(1 for job in self.initial_job_ads if job['job_id'] in filled_job_ids)
        unfilled_count = total_positions - filled_count

        self.unfilled_positions = unfilled_count

        self.logger.info(f"Firm {self.name} (ID: {self.id}): Hiring Results -")
        self.logger.info(f"  - Total Job Ads Published: {total_positions}")
        self.logger.info(f"  - Positions Filled: {filled_count}")
        self.logger.info(f"  - Positions Left Unfilled: {unfilled_count}")

        return {
        "total_positions": total_positions,
        "filled_positions": filled_count,
        "unfilled_positions": unfilled_count
         }
   
    def apply_strategy(self, salary):
        """
        Apply one of two strategies:
        1) Improve wages, leave WFH unchanged.
        2) Improve WFH, leave wages unchanged.
        3) Reduce WFH, leaves wages unchanged.
        """
        # Determine the preferred strategy or experiment with both
        preferred_strategy = self.learning_memory.get('preferred_strategy', None)
        if not preferred_strategy:
           strategies = ['strategy_1', 'strategy_2', 'lower_WFH']       
           weights = [ 0.10, 0.45, 0.45]  # Adjust weights to favor WFH improvement
           preferred_strategy = random.choices(strategies, weights=weights, k=1)[0]
        
        WFH_levels = [0, 0.35, 0.75, 1.0]
        current_level = min(WFH_levels, key=lambda x: abs(x - self.WFH_offer))
        current_index = WFH_levels.index(current_level)


        # Strategy 1: Improve wages
        if preferred_strategy == 'strategy_1':
           adjusted_salary = int(salary * self.wage_multiplier)
           adjusted_WFH_offer = self.WFH_offer  # Keep WFH offer unchanged
        
        elif preferred_strategy == 'strategy_2':
        # Improve WFH offer (+1 level)
            adjusted_salary = salary  # Keep salary
            if current_index < len(WFH_levels) - 1:
               new_index = current_index + 1
            else:
               new_index = current_index  # Already at max WFH
            adjusted_WFH_offer = WFH_levels[new_index]

        elif preferred_strategy == 'lower_WFH':
           # Reduce WFH offer (-1 level)
            adjusted_salary = salary  # Keep salary
            if current_index > 0:
               new_index = current_index - 1
            else:
               new_index = current_index  # Already at minimum WFH
            adjusted_WFH_offer = WFH_levels[new_index]

        else:
           # Fallback (shouldn't happen)
           adjusted_salary = salary
           adjusted_WFH_offer = self.WFH_offer

        return adjusted_salary, adjusted_WFH_offer
       
    def choose_best_strategy(self):
        """
        Selects the best-performing strategy based on historical success rates.
        If data is insufficient, defaults to a random strategy.
        """
        strategy_perf = self.learning_memory['strategy_performance']
        best_strategy = None
        best_success_rate = -1  # Start below any possible real value
 
        for strategy, stats in strategy_perf.items():
            attempts = stats['attempts']
            filled = stats['filled_positions']

            if attempts == 0:
               continue  # No data yet, skip this strategy

            success_rate = filled / attempts
            if success_rate > best_success_rate:
                best_success_rate = success_rate
                best_strategy = strategy

        available_strategies = ['strategy_1', 'strategy_2', 'lower_WFH']
        available_weights = [0.10, 0.45, 0.45]

        if self.WFH_offer >= 1.0 and 'strategy_2' in available_strategies:
             idx = available_strategies.index('strategy_2')
             available_strategies.pop(idx)
             available_weights.pop(idx)

        if self.WFH_offer <= 0 and 'lower_WFH' in available_strategies:
             idx = available_strategies.index('lower_WFH')
             available_strategies.pop(idx)
             available_weights.pop(idx)
       
        # Validate if best strategy is still feasible
        if best_strategy not in available_strategies:
             fallback = random.choices(available_strategies, weights=available_weights, k=1)[0]
             self.learning_memory['preferred_strategy'] = fallback
             self.logger.info(f"Firm {self.name} fallback to feasible strategy: {fallback}")
             return fallback
        else:
             self.learning_memory['preferred_strategy'] = best_strategy
             self.logger.info(f"Firm {self.name} selected best strategy: {best_strategy} (Success rate: {best_success_rate:.2f})")
             return best_strategy
        
    def calculate_labor_costs(self):
        """
        Calculate labour costs based on the current worker wages.
        """
        self.labor_costs = sum(worker.current_wage for worker in self.workers)
        return self.labor_costs

    def calculate_firm_profits(self, price_per_unit=137.5, cost_rate=0.01):
        """
        Calculate firm profits based on revenue, labor costs, and other costs.
        """
     

        # Calculate revenue
        self.calculate_revenue(price_per_unit)

        # Calculate costs
        self.calculate_labor_costs()
        self.other_costs = self.capital * cost_rate

        # Calculate surplus (profit)
        if self.revenue > 0:
            surplus = self.revenue - (self.labor_costs + self.other_costs)
            surplus_per_worker = surplus / len(self.workers) if len(self.workers) > 0 else 0
            average_wage_per_worker = self.labor_costs / len(self.workers) if len(self.workers) > 0 else 0      
        else:
            surplus = 0
            surplus_per_worker = 0
            average_wage_per_worker = 0

        self.logger.info(
                f"Firm {self.name}, Revenue: £{self.revenue:,.2f}, Labor Costs: £{self.labor_costs:,.2f}, "
                f"Other Costs: £{self.other_costs:,.2f}, Surplus: {surplus:,.2f}, "
                f"Surplus per Worker: £{surplus_per_worker:,.2f}, WFH Offer: {self.WFH_offer}, "
                f"Average Wage Per Worker: £{average_wage_per_worker:,.2f}\n"
            )

        return {
            "Year": None,  # To be set in the Economy class
            "Firm Name": self.name,
            "Capital": self.capital,
            "Revenue": self.revenue,
            "Labor Costs": self.labor_costs,
            "Other Costs": self.other_costs,
            "Surplus": surplus,
            "Surplus Per Worker": surplus_per_worker,
            "WFH Offer": self.WFH_offer,
            "Average Wage Per Worker": average_wage_per_worker,
        }
