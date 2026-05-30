import numpy as np
import pandas as pd
import json
import random
import csv
import math
import uuid
import os
import time
from collections import defaultdict
import heapq
import logging
import traceback
from logging import FileHandler
from loggerslr import initialize_logger, initialize_data_logger


# Worker Class
class WorkerAgent:
    def __init__(self, agent_id, age, experience, WFH_preference, current_firm=None, headless= True, Economy=None):
        self.id = agent_id
        self.age = age
        self.experience = experience
        self.initial_experience = experience
        self.current_wage = 0
        self.expected_wage = self.current_wage * 1.10
        self.expectation_adjusted_this_cycle = False    
        self.utility = 0
        self.is_employed = False
        self.WFH_preference = WFH_preference
        self.initial_WFH_preference = self.WFH_preference  # Store initial WFH level
        self.rejected_offers_count = 0
        self.current_firm = current_firm
        self.employment_history = []
        self.rejection_records = []
        self.sent_applications_to_firms = {}
        self.successful_applications = []
        self.failed_applications = []
        self.initial_jobs_to_consider = []  # Visible job opportunities from the Job Board
        self.max_applications = 300 # Change this for sensitivity analysis. Bases is 300
        self.level_up_year = self.calculate_level_up_year()  # When the worker should level up
        self.applied_jobs = []  # To track applied jobs
        self.applied_jobs_per_firm = {}  # To track applied jobs per firm
        self.job_offers = []    # To track offers received after application
        self.Economy = Economy
        self.economy = Economy
        self.cycles_unemployed = 0 #Tracks the number of cycles the worker has been unemployed
        self.is_desperate = False # Tracks if the worker is desperate for a job, i.e, it has been unemployed for too long. 
        self.WFH_weight = self.WFH_preference
        self.wage_weight = 1 - self.WFH_weight 
        self.random_instance = Economy.random_instance 
        self.learning_memory = {
            'wage_multiplier': 1.0,  # Adjust wages downward if struggling (default: unchanged)
            'WFH_increment': 0,    # 0 = no change, +1 = increase WFH preference, -1 = decrease WFH preference, 
            'strategy_performance': {  # Tracks performance of each strategy
                'unchanged': {'offers_received': 0, 'attempts': 0},
                'lower_wage': {'offers_received': 0, 'attempts': 0},
                'lower_WFH': {'offers_received': 0, 'attempts': 0}
            },
            'preferred_strategy': 'unchanged'  # Initially, workers do not adjust their expectations
        }

        self.headless = getattr(Economy, "headless", False)

        
        log_dir = os.path.join(os.getcwd(), "output", "workers")
        log_filename = f'Worker{self.id}.txt'
        self.logger = initialize_logger(
        logger_name=f'Worker_{self.id}',
        log_dir=log_dir,
        log_filename=log_filename
        )
        self.logger.info(f"Logger initialized for Worker {self.id}")

    

    def log_initial_jobs_to_consider(self):
        """
        Logs the current list of initial_jobs_to_consider.
        """
        self.logger.info(
            f"Worker {self.id}: initial_jobs_to_consider contains {len(self.initial_jobs_to_consider)} jobs."
        )
        for idx, job in enumerate(self.initial_jobs_to_consider, start=1):
            self.logger.info(
                f"   [{idx}] Firm: {job['firm_name']}, Position: {job['position_level']}, "
                f"Wage: £{job['wage']}, WFH Offer: {job['WFH_offer']}"
            )

    def log_status(self, cycle, batch_log_list):
        data = {
            "Cycle": cycle,
            "Worker ID": self.id,
            "Age": self.age,
            "Experience": self.experience,
            "Current Wage": self.current_wage,
            "Utility": self.utility,
            "Employed": self.is_employed,
            "WFH Preference":self.WFH_preference

        }
        batch_log_list.append(data)

    def gain_experience(self):
        if self.is_employed:
            self.experience +=1
            if self.experience % 5 == 0:
               self.logger.info(f"Worker {self.id} gained more experience. New experience: {self.experience} years.\n")

    def increment_age(self):
        self.age += 1
        if self.age % 5 == 0:
            self.logger.info(f"Worker {self.id} is now {self.age} years old.\n")


    def update_job_search_strategy(self):
        """
        Updates the worker's job-seeking strategy based on past failures and successes.
        Workers will adjust either wage expectations, WFH flexibility, or keep trying the same.
        """
        self.logger.debug("⚠️ update_job_search_strategy() called. Call stack:\n" +
                      "".join(traceback.format_stack()))

        past_strategy = self.learning_memory['preferred_strategy']
        strategy_perf = self.learning_memory['strategy_performance']

        # Track performance of the last strategy
        strategy_perf[past_strategy]['attempts'] += 1
        if self.job_offers:
             strategy_perf[past_strategy]['offers_received'] += 1

        # Desperation mode: triggered after 3+ cycles unemployed
        if self.cycles_unemployed >= 3 and not self.is_desperate: #changed this for sensitivity analysis. Base scenario is 3.
             self.is_desperate = True
             self.logger.info(f"Worker {self.id} is now in desperation mode after {self.cycles_unemployed} unemployed cycles.")
             old_wfh = self.WFH_preference
             self.lower_expectations()
             new_wfh = self.WFH_preference
             self.logger.info( f"Worker {self.id}: Adjusted WFH preference from {old_wfh:.2f} to {new_wfh:.2f} due to desperation.\n")
         
             
        # Calculate success rate of strategies
        success_rates = {
            strategy: (data['offers_received'] / data['attempts']) if data['attempts'] > 0 else 0
            for strategy, data in strategy_perf.items()
        }

        # Choose the best strategy based on performance
        if all(rate == 0 for rate in success_rates.values()):
             new_strategy = self.random_instance.choice(['lower_wage', 'lower_WFH', 'unchanged'])
        else:
             new_strategy = max(success_rates, key=success_rates.get)

        self.learning_memory['preferred_strategy'] = new_strategy

        # Apply the strategy to the worker's decision-making process
        if new_strategy == 'lower_wage':
            self.learning_memory['wage_multiplier'] *= 0.9  # Reduce expected wage by 10%
        elif new_strategy == 'lower_WFH':
            self.lower_expectations()  # Lower WFH preference
        elif new_strategy == 'unchanged':
            self.learning_memory['wage_multiplier'] = 1.0   # Reset wage multiplier
            self.learning_memory['WFH_increment'] = 0  # Reset WFH increment (i.e., it does not move from where it is)
        self.logger.info(f"Worker {self.id}: Updated job search strategy to {new_strategy}") 
        

    def receive_job_ads(self, initial_jobs_to_consider):
        """
        Optimized version of receive_job_ads to improve performance.
         """
        present_utility = round(self.calculate_utility_function(self.current_wage), 2)
        self.logger.info(f"Worker {self.id}: Present base utility: {present_utility}, Wage: {self.current_wage}")


        if not initial_jobs_to_consider:
           self.logger.info(f"Worker {self.id}: No job ads received. Moving to next cycle.")
           self.applied_jobs = []
           return self.applied_jobs

        # **Apply Strategy BEFORE Filtering**
        strategy_wage = self.expected_wage * self.learning_memory['wage_multiplier']
        
        # Adjust WFH preference based on learning memory and on discrete levels
        # Define the possible discrete values of WFH preference
        # 0 = in-office, 0.35 = hybrid, 0.75 = flexible, 1.0 = fully remote
        WFH_levels = [0, 0.35, 0.75, 1.0]
        current_index = WFH_levels.index(self.WFH_preference)
        increment = self.learning_memory['WFH_increment']  # Should now be an integer, e.g., -1, 0, or +1
        new_index = max(0, min(current_index + increment, len(WFH_levels) - 1))  # Keep index within bounds
        adjusted_WFH_threshold = WFH_levels[new_index]


         #Enforce a wage floor for employed workers (aim for 10% raise)
        if self.is_employed:
             wage_floor = self.current_wage * 1.10 #wage expectation is, at least, 10% higher than the actual wage. Change this for sensitivity analysis.  Base is 1.10
             adjusted_wage_expectation = max(strategy_wage, wage_floor)
             self.logger.info(
                 f"Worker {self.id}: Enforcing wage floor due to employment. "
                 f"Min acceptable wage: £{adjusted_wage_expectation:.2f} (strategy: £{strategy_wage:.2f}, floor: £{wage_floor:.2f})"
                 )
             
        else:
            adjusted_wage_expectation = strategy_wage
            self.logger.info(
                     f"Worker {self.id}: Adjusted wage expectation (unemployed) = £{adjusted_wage_expectation:.2f} "
                     f"(multiplier: {self.learning_memory['wage_multiplier']:.2f})"
                    )
    
        self.logger.info(
                     f"Worker {self.id}: Adjusted WFH preference = {adjusted_WFH_threshold:.2f}"
                     )

       # Precompute experience level filtering
        if self.experience < 4:
           allowed_level = 'junior'
        elif 4 <= self.experience <= 9:
           allowed_level = 'mid-level'
        else:
           allowed_level = 'experienced'

        # **Step 1: Filter first** (remove unwanted jobs immediately)
        # Normalize current firm name for comparison.
        # current_firm may be a string initially, and later a Firm object.
        current_firm_name = getattr(self.current_firm, 'name', self.current_firm)

        job_ads_filtered = [
            job for job in initial_jobs_to_consider
            if job['position_level'] == allowed_level and job['firm_name'] != current_firm_name
        ] 

        if not job_ads_filtered:
            self.logger.info(f"Worker {self.id}: No suitable jobs found after filtering.")
            self.applied_jobs = []
            return self.applied_jobs

        # **Step 2: Precompute Utilities** (Avoid duplicate function calls)
        for job in job_ads_filtered:
            base_utility = round(self.calculate_utility_function(job['wage']), 2)
            WFH_satisfaction = 1 - abs(self.WFH_preference - job.get('WFH_offer', 0))
            job['adjusted_utility'] = round(base_utility * WFH_satisfaction, 2)

        # **Step 3: Sort by adjusted utility (not just wage)**
        job_ads_sorted = sorted(job_ads_filtered, key=lambda x: x['adjusted_utility'], reverse=True)

        self.logger.info(f"Worker {self.id}: Evaluating {len(job_ads_sorted)} job ads after filtering & sorting.")

        # **Step 4: Apply to jobs**
        self.applied_jobs = []
        self.applied_jobs_per_firm = {}
        applied_firms = set()

        for job in job_ads_sorted:
             if len(self.applied_jobs) >= self.max_applications:
                 break  # Stop early
             
             firm_id = job['firm_id']

             if job['firm_id'] in applied_firms:
                continue  # Skip duplicates
             
             if firm_id not in self.applied_jobs_per_firm:
                self.applied_jobs_per_firm[firm_id] = []

             if job['job_id'] in self.applied_jobs_per_firm[firm_id]:
                continue    

             # Decision logic
             high_utility = job['adjusted_utility'] > present_utility
             high_wage = (self.current_wage == 0) or (job['wage'] >= adjusted_wage_expectation)

             if high_utility or high_wage:  # Apply if either condition is met
               self.applied_jobs.append(job)
               self.applied_jobs_per_firm[firm_id].append(job['job_id'])
               applied_firms.add(job['firm_id'])

        self.logger.info(f"Worker {self.id}: Applied to {len(self.applied_jobs)} jobs.")

        for firm, jobs in self.applied_jobs_per_firm.items():
            self.logger.debug(f"Worker {self.id}: Applied to {len(jobs)} jobs at Firm {firm}.")

        return self.applied_jobs

    def receive_job_offer(self, offer):
        """
        Method to receive and store job offers
        (from the Firms to Applicants) after Workers have applied/competed the first time.
        """
        self.job_offers.append(offer)
        self.logger.info(f"Worker {self.id}: Received job offer from Firm {offer['firm_name']} for £{offer['wage']} with WFH {offer['WFH_intensity']}.")

    def send_applications_to_firms(self):
        """
        Sends applications to the respective firms based on self.applied_jobs.
        log_file_path (str): Path to the file where logs of sent applications will be saved.
        """
        if not self.applied_jobs:
            self.logger.info(f"Worker {self.id}: No applications to send.")
            return

        # Reset tracking structures
        self.sent_applications_to_firms = {}
        self.successful_applications = []
        self.failed_applications = []


        # Send application to each firm for applied jobs
        for job in self.applied_jobs:
            application = {
                  'worker_name': self.id,
                  'worker_experience': self.experience,
                  'firm_id': job['firm_id'],
                  'position_level': job['position_level'],
                  'salary': job['wage'],
                  'WFH_intensity': job['WFH_offer'],
                  'worker': self,
                  'worker_age': self.age,
                  'application_id': job['job_id'],
                  'job_id': job['job_id']
            }
            firm = next((f for f in self.Economy.firms if f.id == job['firm_id']), None)
            if not firm:
                # record failure
                self.failed_applications.append((job['firm_id'], job['job_id'], "Firm not found"))
                self.logger.warning(f"Worker {self.id}: Firm ID {job['firm_id']} not found.")
                continue

            # send application
            firm.receive_job_application(application)

            # record success
            self.successful_applications.append((firm.id, job['job_id']))
            self.sent_applications_to_firms.setdefault(firm.id, []).append(job['job_id'])

            self.logger.debug(
                f"Worker {self.id}: Sent application for job {job['job_id']} "
                f"to Firm {firm.name} (ID {firm.id})."
            )

        # summary logging
        self.logger.info(
            f"Worker {self.id}: {len(self.successful_applications)} successful, "
            f"{len(self.failed_applications)} failed application(s)."
        )
        for firm_id, jobs in self.sent_applications_to_firms.items():
            self.logger.info(
                f"  → Sent {len(jobs)} application(s) to Firm {firm_id}."
            )
        if self.failed_applications:
            for firm_id, job_id, reason in self.failed_applications:
                self.logger.info(
                    f"  ✗ Failed to send application for job {job_id} at Firm {firm_id}: {reason}"
                )

    def finalize_decision(self, cycle): #ensure that the new utility is updated after accepting the job
        """
        Decide on the best offer received, based on utility and salary.
        Add the following line to EXCLUED on the job searchers from the simulation:

        if self.is_employed:
             self.logger.info(f"Worker {self.id} is already employed. No need to evaluate offers.\n")
             return
        """

        if not self.job_offers:
              self.logger.info(f"Worker {self.id} received no offers.\n")
              return


        self.job_offers.sort(
            key=lambda x: self.calculate_utility_function(x['wage']),
            reverse=True
        )

        self.logger.info(f"Worker {self.id}: Evaluating {len(self.job_offers)} received offers.")
        for offer in self.job_offers:
            utility = self.calculate_utility_function(offer["wage"])
            self.logger.info(
                f"Offer from Firm {offer['firm_id']}: wage=£{offer['wage']}, "
                f"WFH={offer['WFH_intensity']}, utility={utility}\n"
            )
        
        # Accept the best offer
        best_offer = self.job_offers[0]
        self.accept_offer(best_offer)

        # Update expected wage based on accepted offer
        self.expected_wage = max(self.expected_wage, best_offer["wage"] * 1.10)
        self.logger.info(f"Worker {self.id}: Updated expected wage to £{self.expected_wage:.2f} after accepting offer.\n")

        # Reset learning memory strategy performance 
        self.learning_memory["strategy_performance"] = {
             "unchanged": {"offers_received": 0, "attempts": 0},
             "lower_wage": {"offers_received": 0, "attempts": 0},
             "lower_WFH": {"offers_received": 0, "attempts": 0}
             }
        self.learning_memory["preferred_strategy"] = "unchanged"
        
        #Notify rejected firm BEFORE clearing offers 
        for offer in self.job_offers[1:]:
            firm_id = offer["firm_id"]
            if hasattr(self.economy, 'firms'):
                firm = next((f for f in self.economy.firms if f.id == firm_id), None)
                if firm:
                    firm.rejected_applicants.append(self)
                    self.logger.info(f"Workers {self.id}: Rejected offer from Firm {firm.id}.\n")

        self.job_offers.clear()
        
        self.logger.info(f"Worker {self.id} is now employed.\n")
        self.logger.info(f"Worker {self.id} accepted the offer from Firm {best_offer['firm_id']} for £{best_offer['wage']}.\n")
        
        hiring_message = f"Cycle {cycle}: Worker {self.id} is now working at Firm {best_offer['firm_id']} in the position {best_offer['position_level']}"

        if getattr(self.economy, 'worker_hiring_logs', None) is not None:
             self.economy.worker_hiring_logs.append(hiring_message)
        elif hasattr(self.economy, 'update_log'):
            self.economy.update_log(hiring_message) 


        return best_offer

    def reset_job_search(self):
        """
        Reset applications and offers for the next cycle.
        """
        self.applied_jobs = []
        self.job_offers = []
        self.initial_jobs_to_consider = []
        self.rejected_offers_count = 0
        self.expectation_adjusted_this_cycle = False

    def is_retired(self):
        if self.age >= 65:
            self.current_firm = None
            self.is_employed = False
            self.employment_history.append("Retired")
            return True
        return False

    def calculate_utility_function(self, wage):
        """
        Calculate the utility based on wage and WFH intensity.
        Logs the calculated utility to a specified log file.

        Args:
          wage (float): The wage offered.
          WFH_intensity (float): The intensity of work-from-home offer.

        Returns:
        float: The calculated utility rounded to two decimal places.
        """
        if wage <= 0:
            return 0

        utility = math.log(wage)

        return round(utility,2)

    
    def accept_offer(self, offer):
        self.current_wage = offer['wage']
        firm_id = offer['firm_id']

        firm = next((f for f in self.economy.firms if f.id == firm_id), None)
        if not firm:
            raise ValueError(f"Firm with ID {firm_id} not found in the economy.")

        self.logger.info(f"Worker {self.id} accepted the offer from Firm {firm_id} for £{offer['wage']}.\n")
        old_firm = self.current_firm

        # Remove this worker from every other firm before adding them to the new firm.
        # This prevents duplicate firm memberships even if current_firm is stale, None, or a string.
        for existing_firm in self.economy.firms:
            if existing_firm is not firm and self in existing_firm.workers:
                existing_firm.workers.remove(self)

        self.current_firm = firm
        if self not in self.current_firm.workers:
           self.current_firm.workers.append(self)

        self.is_employed = True
        self.rejected_offers_count = 0

        #  Remove filled job ad from all lists
        job_id = offer.get('job_id')
        if job_id is None:
            self.logger.warning(f"Offer received without a job_id! Cannot remove job ad.")
        else:
            if hasattr(firm, "filled_positions"):
                if job_id not in firm.filled_positions:
                   firm.filled_positions.append(job_id)
                   self.logger.info(f"✅ Firm {firm.name}: Job ID {job_id} marked as filled.")
                else:
                   self.logger.info(f"⚠️ Job ID {job_id} was already marked as filled!")
            else:
                self.logger.info(f"Firm {firm.name} does not have 'filled_positions' attribute.")
             
            
        try:
            firm.remove_filled_job_ad(job_id)
        except Exception as e:
            self.logger.warning(f"Firm {firm.name}: remove_filled_job_ad failed for job_id={job_id}: {e}")

        # Update ID if previously unemployed
        if self.id.startswith("Unemployed_"):
            old_id = self.id
            category = self.id.split("_")[1]
            self.id = f"{category}_{self.economy.get_next_worker_id()}"
            self.logger.info(f"Worker {old_id} has been assigned a new ID: {self.id}.\n")

        # Remove from unemployed list
        if self.economy and self in self.economy.unemployed_workers:
            self.economy.unemployed_workers.remove(self)
            self.logger.info(f"Worker {self.id} is removed from unemployed list.\n")
  
        self.economy.calculate_total_unemployed()

    def check_and_lower_expectations(self):
        """
        Checks if no offers were received in the cycle and calls lowers expectations method accordingly.
        a realistic fallback of £15,000 for minimum wage if unemployed 
        """

        if self.expectation_adjusted_this_cycle:
             self.logger.debug(f"Worker {self.id}: Already adjusted expectations this cycle. Skipping.")
             return

        self.expectation_adjusted_this_cycle = True  # Prevent further adjustment this cycle. 

        fallback_minimum = 15000 #Floor wage for unemployed workers
        min_expected = max(self.current_wage * 0.9, fallback_minimum)

        self.logger.debug(f"Worker {self.id}: Entered check_and_lower_expectations method.")
    
        if not self.applied_jobs:
            self.logger.info(
               f"Worker {self.id}: No applications sent this cycle. No need to adjust expectations"
               )
            return

        if not self.job_offers:
            self.logger.info(
              f"Worker {self.id}: Received no job offers this cycle. Adjusting expectations."
            )

            self.logger.debug(f"Worker {self.id}: Called update_job_search_strategy() at end of cycle.")

            self.lower_expectations()

            # Lower expected wage by 5%
            if hasattr(self, "expected_wage"):
                new_expected = self.expected_wage * 0.95
   
                if self.is_employed:
                    self.expected_wage = max(new_expected, self.current_wage)
                else:
                    self.expected_wage = max(new_expected, min_expected)
            else: 
                self.expected_wage = self.current_wage if self.is_employed else fallback_minimum
                     # Do not let expected wage fall below current wage if employed
            
            self.logger.info(
                   f"Worker {self.id}: Adjusting **expected wage** for future applications. "
                   f"New expectation: £{self.expected_wage:.2f}."
             
            )

            self.update_job_search_strategy()
        else:
            self.logger.info(
            f"Worker {self.id}: Offers received this cycle. No need to adjust expectations."
            )

    def lower_expectations(self):
        """
        Lowers worker's expectations by adjusting WFH.

        """
        # Define the possible discrete values of WFH preference
        WFH_levels = [0, 0.35, 0.75, 1.0]

        # Get the current index of the worker's WFH preference in the levels list
        current_index = WFH_levels.index(self.WFH_preference)
        initial_index = WFH_levels.index(self.initial_WFH_preference)

        if current_index > 0 and current_index > (initial_index -1): 
           original_WFH = self.WFH_preference
           self.WFH_preference = WFH_levels[current_index - 1]  # Move to the next lower level
           self.wage_weight = 1 - self.WFH_preference if self.WFH_preference > 0 else 1.0
           self.logger.info(
                f"Worker {self.id}: Lowered WFH preference from {original_WFH:.2f} to {self.WFH_preference:.2f}, "
                f"and increased wage weight to {self.wage_weight:.2f}."
            )
        else:
             self.logger.info(
                 f"Worker {self.id}: Reached minimum allowed WFH preference based on initial level ({self.initial_WFH_preference})."
            )


    def calculate_level_up_year(self):
        """
        Calculate the year in which the worker transitions to the next experience level.
        """
        if self.experience < 4:  # Junior
            return 4 - self.experience  # Years until mid-level
        elif 4 <= self.experience <= 9:  # Mid - level
            return 9 - self.experience  # Years until experienced
        else:  # experienced
            return None  # Already at the top level.

    def level_up(self, current_time):
        """
        Updates the worker's wage and reset their level up year if they qualify.
        """
        if self.level_up_year is not None and current_time >= self.level_up_year:
            if self.experience < 4:  # Move from Junior to Mid-level
                self.current_wage = self.random_instance.randint(38000, 45000)
                self.level_up_year += 3  # Mid-Level Duration
            elif 4 <= self.experience <= 9:  # Move from Mid-level to Experienced
                self.current_wage = self.random_instance.randint(47000, 55000)
                self.level_up_year = None  # No further levels.
                self.logger.info(f"Worker {self.id} leveled up to {self.current_wage} at year {current_time}\n")


    def rejected_application(self, job_id= None, firm_id = None, position_level = None, cycle=None):
        """
        Handles the rejection of a job offer and adjusts worker expectations accordingly.
        """
        
        total_applied = len(self.applied_jobs)  # Get the number of jobs the worker applied for    
        if self.rejected_offers_count >= total_applied:
               self.logger.debug(f"Worker {self.id}: Already logged {self.rejected_offers_count}/{total_applied} rejections — skipping duplicate.")
               return
        self.rejected_offers_count += 1
        rejection_rate = self.rejected_offers_count / total_applied if total_applied > 0 else 0

        #self.rejected_offers_count = min(self.rejected_offers_count, total_applied)

        if not hasattr(self, "rejection_records"):
            self.rejection_records = []

        self.rejection_records.append({
            "cycle": cycle,
            "firm_id": firm_id,
            "job_id": job_id,
            "position_level": position_level
        })

        self.logger.debug(f"Worker {self.id}: Rejected job offer. Total rejections: {self.rejected_offers_count}/{total_applied} "
                     f"({rejection_rate:.2%} rejection rate).")

