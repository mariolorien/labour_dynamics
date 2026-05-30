import random
import os
import copy
import uuid
from collections import defaultdict
import heapq
from config import ENABLE_WFH, POSITION_LEVELS, POSITION_WAGE_RANGES, WFH_LEVELS
from logger import initialize_logger, initialize_data_logger


def closest_wfh_level(value):
    return min(WFH_LEVELS, key=lambda level: abs(level - value))


# Firm Class (HEADLESS / TERMINAL-ONLY)
class Firm:
    def __init__(self, firm_id, name, productivity, capital, WFH_offer=None, Economy=None):
        self.enable_wfh = bool(ENABLE_WFH)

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
        self.wage_multiplier = 1.0
        self.initial_wage_multiplier = self.wage_multiplier
        self.open_positions = 0
        self.job_ads = []                       # all current (unfilled) job ads
        self.job_ads_by_id = {}                 # optional index if needed later
        self.job_ads_junior = []
        self.job_ads_mid = []
        self.job_ads_experienced = []

        # --- Neutralize WFH at the source (but keep the field for schema compatibility)
        if self.enable_wfh:
            self.WFH_offer = 0.0 if WFH_offer is None else WFH_offer
        else:
            self.WFH_offer = 0.0

        self.wfh_hiring_log = defaultdict(list)
        self.WFH_history = [self.WFH_offer]
        self.initial_WFH_offer = self.WFH_offer

        self.job_applications = []                     # raw applications
        self.hiring_failures = 0
        self.filled_positions = []                     # list of job_ids filled this cycle
        self.unfilled_positions = 0                    # integer count this cycle
        self.last_logged_cycle = None
        self.offers_made = []                          # track workers we sent offers to
        self.offer_sent = {}                           # optional: offers sent per cycle
        self.job_offers = []                           # mirror of offers_made if needed
        self.new_job_ads = []                          # new ads created this cycle (for logs)
        self.total_ads_this_cycle = 0
        self.initial_job_ads = []                      # snapshot list at time of posting
        self.application_by_position = defaultdict(list)  # key: (firm_id, level) -> [(exp, age, id, app)]
        self.heaps_by_position = defaultdict(list)
        self.level_up_years = []
        self.offer_records = []                        # detailed job-offer records
        self.learning_memory = {
            'wage_multiplier': 1.0,
            'WFH_increment': 0,
            'strategy_performance': {
                'strategy_1': {'filled_positions': 0, 'attempts': 0},
                'strategy_2': {'filled_positions': 0, 'attempts': 0},
                'lower_WFH':  {'filled_positions': 0, 'attempts': 0},
            },
            'preferred_strategy': None
        }
        self.Economy = Economy
        self.rejected_applicants = []
        self.applicant_counters = defaultdict(int)

        self.logger = initialize_logger(
            logger_name=f'Firm_{self.name}_{self.id}',
            log_dir=os.path.join(os.getcwd(), "output"),
            log_filename=f'firm_{self.name}_{self.id}.txt',
        )

        # Data Logger (CSV)
        csv_file = os.path.join(os.getcwd(), "output", f'firm_{self.name}_{self.id}.csv')
        self.csv_logger = initialize_data_logger(csv_file, 'csv', columns=[
            "Cycle", "Firm ID", "Firm Name", "Revenue", "Labor Costs", "Surplus"
        ])

    # ----------------- Logging / status -----------------

    def log_status(self, cycle):
        data = {
            "Cycle": cycle,
            "Firm ID": self.id,
            "Firm Name": self.name,
            "Revenue": self.calculate_revenue(price_per_unit=137.5),
            "Labor Costs": self.calculate_labor_costs(),
            "Surplus": self.calculate_revenue(price_per_unit=137.5) - self.calculate_labor_costs()
        }
        self.csv_logger(data)
        self.logger.info(f"Firm {self.name} Status: {data}")

    def calculate_total_experience(self):
        return sum(worker.experience for worker in self.workers)

    # ----------------- Applications flow -----------------

    def receive_job_application(self, application):
        """
        Processes incoming job applications:
        1) Prevent duplicate applications to the same (firm, position_level).
        2) Store in structures for later evaluation.
        """
        firm_id = application['firm_id']
        position_level = application['position_level']
        worker_id = application['worker_name']
        worker_experience = application['worker_experience']
        worker_age = application['worker_age']

        # Ensure tracking structure exists (defaultdict already handles this)
        key = (firm_id, position_level)

        # Check for duplicate applications
        existing_worker_ids = {app[2] for app in self.application_by_position[key]}
        if worker_id in existing_worker_ids:
            self.logger.debug(f"Firm {self.name}: Duplicate application from Worker {worker_id} for {position_level}. Skipping.")
            return

        # Store
        self.job_applications.append(application)
        self.application_by_position[key].append(
            (worker_experience, worker_age, worker_id, application)
        )
        self.applicant_counters[position_level] += 1

        self.logger.debug(
            f"Firm {self.name}: received application (pos={position_level}) from Worker {worker_id} "
            f"(exp={worker_experience}, age={worker_age}). Count now: {len(self.application_by_position[key])}"
        )
        self.log_applicant_counts()

    def log_applicant_counts(self):
        if self.applicant_counters:
            counts = ', '.join([f"{level}: {count}" for level, count in self.applicant_counters.items()])
            self.logger.debug(f"Firm {self.name} (ID: {self.id}): Applicants per level -> {counts}")
        else:
            self.logger.info(f"Firm {self.name} (ID: {self.id}): No applicants yet.")

    def reset_log_applicant_counter(self):
        self.applicant_counters = defaultdict(int)
        self.logger.info(f"Firm {self.name} (ID: {self.id}): Reset applicant counter for the next cycle.\n")

    def prepare_heaps(self):
        """
        Convert all application lists into heaps for efficient retrieval of top candidates.
        Called before evaluate_applications().
        """
        self.heaps_by_position = {}
        for key, applications in self.application_by_position.items():
            # Max-heap by experience (negate), tie-breaker: younger age
            heap = [(-exp, app['worker_age'], id(app), app) for (exp, worker_age, w_id, app) in applications]
            heapq.heapify(heap)
            self.heaps_by_position[key] = heap

    def evaluate_applications(self, cycle):
        """
        Match applicants to specific job openings, rank by (experience desc, age asc),
        and send offers. Returns (offers_made, offer_records).
        """
        # Reset per-cycle offer tracking before any early return.
        self.offers_made = []
        self.job_offers = []

        if not self.job_applications:
            self.logger.debug(f"Firm {self.name}: No applications received. Skipping evaluation.")
            return []

        self.filled_positions = []  # reset for this cycle
        self.logger.info(f"Firm {self.name}: Evaluating {len(self.job_applications)} job applications.")

        # 1) Group applications by level
        applications_by_level = {level: [] for level in POSITION_LEVELS}
        for application in self.job_applications:
            applications_by_level[application['position_level']].append(application)

        # 2) Group ads by level
        job_ads_by_level = {
            'junior':      self.job_ads_junior[:],
            'mid-level':   self.job_ads_mid[:],
            'experienced': self.job_ads_experienced[:]
        }

        # 3) Track unmatched jobs by level
        unmatched_jobs = {level: set() for level in POSITION_LEVELS}
        for level in job_ads_by_level:
            for job in job_ads_by_level[level]:
                unmatched_jobs[level].add(job['job_id'])

        self.logger.debug(f"Firm {self.name}: Unmatched job ids (by level): {unmatched_jobs}")

        # 4) Build map job_id -> applicants for that job
        job_applicants_map = defaultdict(list)
        for level in POSITION_LEVELS:
            for application in applications_by_level[level]:
                job_id = application.get('application_id')
                if job_id is None:
                    self.logger.debug(f"Firm {self.name}: Application missing job_id; skipping.")
                    continue
                if job_id in unmatched_jobs[level]:
                    unmatched_jobs[level].remove(job_id)
                    job_applicants_map[job_id].append(application)

        # 5) For each job, rank applicants & send offer to best
        self.offers_made = []
        self.job_offers = []
        hired_workers = set()  # to avoid multiple offers to the same worker

        for level in POSITION_LEVELS:
            if not job_ads_by_level.get(level):
                self.logger.info(f"Firm {self.name}: No job ads available for {level}. Skipping.")
                continue

            for job in job_ads_by_level[level]:
                job_id = job['job_id']
                applicants = job_applicants_map.get(job_id, [])
                if not isinstance(applicants, list):
                    self.logger.warning(f"Firm {self.name}: Unexpected applicants structure for job {job_id}. Skipping.")
                    continue

                if not applicants:
                    self.logger.debug(f"Firm {self.name}: Job {job_id} ({level}) received NO applications.")
                    continue

                # Build heap for this job
                heap = []
                for application in applicants:
                    worker_id = application['worker_name']
                    experience = application['worker_experience']
                    worker_age = application['worker_age']
                    application['job_id'] = job_id  # ensure present

                    if worker_id not in hired_workers:
                        heapq.heappush(heap, (-experience, worker_age, worker_id, application))

                if not heap:
                    self.logger.warning(f"Firm {self.name}: Heap empty for job {job_id}. No offer sent.")
                    continue

                positions_available = 1
                while heap and positions_available > 0:
                    neg_exp, best_age, best_worker_id, best_application = heapq.heappop(heap)
                    if best_worker_id in hired_workers:
                        continue

                    hired_workers.add(best_worker_id)

                    # record offer detail (for logs/analysis)
                    self.offer_records.append({
                        'worker_id': best_worker_id,
                        'experience': -neg_exp,
                        'age': best_age,
                        'job_id': job_id,
                        'cycle': cycle,
                        'wage': best_application['salary'],
                        'WFH_offer': 0.0 if not self.enable_wfh else best_application.get('WFH_intensity', self.WFH_offer),
                        'position_level': level,
                        'firm_id': self.id,
                        'firm_name': self.name,
                        'application_id': best_application['application_id']
                    })

                    best_application['job_id'] = job_id
                    best_application['position_level'] = level

                    # track offers_made (workers)
                    self.offers_made.append(best_application['worker'])

                    # send the offer
                    self.send_job_offer(applicant=best_application, cycle=cycle)
                    self.logger.debug(
                        f"Firm {self.name}: Sent offer to {best_worker_id} for job {job_id} ({level})."
                    )
                    positions_available -= 1

                if positions_available == 0 and job_id in job_applicants_map:
                    del job_applicants_map[job_id]

        self.logger.info(f"Firm {self.name}: Sent {len(self.offers_made)} total job offers. Waiting for responses.")
        self.job_offers.extend(self.offers_made)
        return self.offers_made, self.offer_records

    def reject_remaining_applicants(self, cycle):
        """
        Reject all remaining candidates still in heaps (i.e., who didn't get the top offer).
        """
        if not self.job_applications:
            return

        for job in self.job_applications:
            position_level = job['position_level']
            key = (self.id, position_level)
            heap = self.heaps_by_position.get(key, [])

            while heap:
                _, _, _, rejected_app = heapq.heappop(heap)
                rejected_worker = rejected_app['worker']
                rejected_worker.rejected_application(
                    job_id=rejected_app.get('application_id'),
                    firm_id=self.id,
                    position_level=rejected_app['position_level']
                )
                self.logger.debug(
                    f"Cycle {cycle}: Firm {self.name}: Rejected Worker {rejected_app['worker_name']} "
                    f"for position {position_level}"
                )

    def send_job_offer(self, applicant, cycle):
        """
        Send a job offer to the chosen applicant.
        """
        job_offer = {
            'firm_id': self.id,
            'firm_name': self.name,
            'position_level': applicant['position_level'],
            'wage': applicant['salary'],
            'WFH_intensity': 0.0 if not self.enable_wfh else self.WFH_offer,
            'job_id': applicant['job_id'],
            'cycle': cycle,
            'worker': applicant['worker'],
            'worker_age': applicant['worker_age']
        }

        # Track economy-wide counters
        if self.Economy:
            self.Economy.total_offers_made += 1
            self.Economy.workers_with_offers.add(applicant['worker'])

        self.logger.info(
            f"Cycle {cycle}: Firm {self.name}: Sent job offer to Worker {applicant['worker'].id} "
            f"for {applicant['position_level']} at £{applicant['salary']}."
        )

        applicant['worker'].receive_job_offer(job_offer)

    # ----------------- Metrics / economics -----------------

    def update_worker_utility(self):
        for worker in self.workers:
            worker.utility = worker.calculate_utility_function(worker.current_wage)
            self.logger.info(f"Firm {self.name}: Worker {worker.id} utility updated to {worker.utility}\n")

    def calculate_l_hours(self):
        return len(self.workers) * 35 * 46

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
        self.revenue = self.productivity * price_per_unit
        return self.revenue

    def update_revenue_growth(self, growth_rate):
        self.growth_rate = growth_rate
        self.revenue = self.revenue * (1 + self.growth_rate)

    def update_worker_wage(self, cycle):
        """
        Update wages when workers move to a new experience category.
        """
        for worker in self.workers:
            if not worker.is_employed:
                continue

            if worker.experience < 4:        # Junior
                min_wage, next_level_experience = 27000, 4
            elif 4 <= worker.experience <= 9:  # Mid-level
                min_wage, next_level_experience = 38000, 10
            else:                             # Experienced
                min_wage, next_level_experience = 47000, float('inf')

            if worker.experience == next_level_experience:
                worker.current_wage = min_wage
                self.logger.info(
                    f"Cycle {cycle}: Worker {worker.id} (exp {worker.experience}): "
                    f"Promoted; wage set to £{worker.current_wage}."
                )
        return self.workers

    # ----------------- Job ads -----------------

    def calculate_and_create_job_ads(self, growth_rate=None, current_time=None):
        """
        Calculate job ads for workforce growth, but only if all previous positions have been filled.
        """
        # keep only unfilled ads
        self.job_ads = [ad for ad in self.job_ads if ad['job_id'] not in self.filled_positions]

        current_workers = len(self.workers)
        retired_workers = sum(1 for worker in self.workers if worker.is_retired())

        self.unfilled_positions = len(self.job_ads)

        if self.unfilled_positions > 0:
            self.logger.info(f"Firm {self.name}: Carrying over {self.unfilled_positions} unfilled positions.")
            additional_workers = self.unfilled_positions
        else:
            # new growth
            if growth_rate is None:
                if current_workers < 5:
                    growth_rate = random.uniform(0.09, 0.15)
                elif current_workers < 10:
                    growth_rate = random.uniform(0.07, 0.12)
                else:
                    growth_rate = random.uniform(0.05, 0.08)

            additional_workers = max(1, int(current_workers * growth_rate)) + retired_workers

            # micro firm hiring dynamics
            if current_workers < 10:
                hiring_probability = random.uniform(0, 1)
                if hiring_probability < 0.5 + (0.1 * self.hiring_failures):
                    additional_workers = 0

        if not isinstance(self.open_positions, int):
            self.open_positions = 0

        self.open_positions = additional_workers
        self.logger.info(f"Firm {self.name}: Current Workers: {current_workers}, Additional Workers: {additional_workers}")

        new_job_ads = []
        if self.unfilled_positions == 0:
            for _ in range(additional_workers):
                position_level = random.choice(POSITION_LEVELS)
                salary = random.randint(*POSITION_WAGE_RANGES[position_level])

                # apply strategy
                adjusted_salary, adjusted_WFH_offer = self.apply_strategy(salary)

                job_ad = {
                    'firm_id': self.id,
                    'firm_name': self.name,
                    'position_level': position_level,
                    'job_id': f"{str(uuid.uuid4())[:8]}_{current_time}",
                    'wage': adjusted_salary,
                    'WFH_offer': adjusted_WFH_offer,
                    'cycle': current_time,
                    'WFH_intensity': adjusted_WFH_offer
                }
                new_job_ads.append(job_ad)

                # store by level
                if position_level == 'junior':
                    self.job_ads_junior.append(job_ad)
                elif position_level == 'mid-level':
                    self.job_ads_mid.append(job_ad)
                else:
                    self.job_ads_experienced.append(job_ad)

        self.job_ads.extend(new_job_ads)
        self.total_ads_this_cycle = len(new_job_ads)

        self.logger.info(f"Firm {self.name}: Created {len(new_job_ads)} new job ads.")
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
            self.logger.debug(f"Firm {self.name}: Removed filled job ad {job_id}.")
        else:
            self.logger.warning(f"Firm {self.name}: Job ID {job_id} not found in job ad lists.")

    # ----------------- Strategy -----------------

    def apply_strategy_changes(self, hiring_results=None):
        """
        Adjust hiring strategy based on success.
        If WFH is disabled, only wage strategy is applied.
        """
        if hiring_results is None:
            self.logger.info(f"Firm {self.name}: No hiring results provided. Skipping strategy changes.")
            return

        unfilled_positions = hiring_results["unfilled_positions"]
        filled_positions = hiring_results["filled_positions"]

        if not hasattr(self, 'wfh_hiring_log'):
            self.wfh_hiring_log = defaultdict(list)

        current_wfh = closest_wfh_level(self.WFH_offer)
        self.wfh_hiring_log[current_wfh].append(filled_positions)

        if unfilled_positions > 0:
            self.logger.info(f"Firm {self.name} is adjusting strategy due to {unfilled_positions} unfilled positions.")

            # choose and record
            strategy = self.choose_best_strategy()
            sp = self.learning_memory['strategy_performance'][strategy]
            sp['attempts'] += 1
            sp['filled_positions'] += filled_positions

            if strategy == 'strategy_1':
                # wage strategy
                wage_increase_factor = 1.01 if self.wage_multiplier > 2.0 else 1.05
                self.wage_multiplier *= wage_increase_factor
                self.logger.info(f"Firm {self.name} increased wages. New multiplier: {self.wage_multiplier:.2f}")

            elif strategy == 'strategy_2' and self.enable_wfh:
                # increase WFH (if enabled)
                current_level = closest_wfh_level(self.WFH_offer)
                current_index = WFH_LEVELS.index(current_level)
                new_index = min(current_index + 1, len(WFH_LEVELS) - 1)
                self.WFH_offer = WFH_LEVELS[new_index]
                self.logger.info(f"Firm {self.name} improved WFH offer. New WFH: {self.WFH_offer:.2f}")

            elif strategy == 'lower_WFH' and self.enable_wfh:
                current_level = closest_wfh_level(self.WFH_offer)
                current_index = WFH_LEVELS.index(current_level)
                new_index = max(current_index - 1, 0)
                self.WFH_offer = WFH_LEVELS[new_index]
                self.logger.info(f"Firm {self.name} reduced WFH offer. New WFH: {self.WFH_offer:.2f}")

            # Full-WFH penalty only when enabled and newly reaching 1.0
            if self.enable_wfh and self.WFH_offer == 1.0 and not hasattr(self, 'full_wfh_penalized'):
                self.productivity *= 0.95
                self.full_wfh_penalized = True
                self.logger.info(f"Firm {self.name} hit full WFH: applying 5% productivity penalty. Productivity: {self.productivity:.2f}")

            # Evaluate strategy performance and set preferred
            perf_1 = self.learning_memory['strategy_performance']['strategy_1']
            perf_2 = self.learning_memory['strategy_performance']['strategy_2']
            perf_3 = self.learning_memory['strategy_performance']['lower_WFH']

            avg_1 = (perf_1['filled_positions'] / perf_1['attempts']) if perf_1['attempts'] > 0 else 0
            avg_2 = (perf_2['filled_positions'] / perf_2['attempts']) if perf_2['attempts'] > 0 else 0
            avg_3 = (perf_3['filled_positions'] / perf_3['attempts']) if perf_3['attempts'] > 0 else 0

            best_avg = max(avg_1, avg_2, avg_3)
            total_attempts = perf_1['attempts'] + perf_2['attempts'] + perf_3['attempts']

            if best_avg < 0.2 and total_attempts >= 3:
                self.logger.info(f"Firm {self.name}: Poor hiring success (avg {best_avg:.2f}). Resetting strategy preference.")
                self.learning_memory['preferred_strategy'] = None
            else:
                if not self.enable_wfh:
                    self.learning_memory['preferred_strategy'] = 'strategy_1'
                else:
                    if best_avg == avg_1:
                        self.learning_memory['preferred_strategy'] = 'strategy_1'
                    elif best_avg == avg_2:
                        self.learning_memory['preferred_strategy'] = 'strategy_2'
                    elif best_avg == avg_3:
                        self.learning_memory['preferred_strategy'] = 'lower_WFH'
                    else:
                        self.learning_memory['preferred_strategy'] = None

            self.WFH_history.append(self.WFH_offer)
            self.logger.debug(f"Firm {self.name}: Updated WFH history: {self.WFH_history}")
        else:
            self.logger.info(f"Firm {self.name}: All positions filled. No strategy changes.")

    def check_hiring_success(self, current_time=None):
        """
        Compute filled vs unfilled positions for this cycle.
        """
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
        Apply strategy to salary/WFH when creating job ads.
        If WFH disabled, only wage strategy applies.
        """
        if not self.enable_wfh:
            adjusted_salary = int(salary * self.wage_multiplier)
            adjusted_WFH_offer = 0.0
            return adjusted_salary, adjusted_WFH_offer

        preferred_strategy = self.learning_memory.get('preferred_strategy', None)
        if not preferred_strategy:
            strategies = ['strategy_1', 'strategy_2', 'lower_WFH']
            weights = [0.1, 0.45, 0.45]
            preferred_strategy = random.choices(strategies, weights=weights, k=1)[0]

        current_level = closest_wfh_level(self.WFH_offer)
        current_index = WFH_LEVELS.index(current_level)

        if preferred_strategy == 'strategy_1':
            adjusted_salary = int(salary * self.wage_multiplier)
            adjusted_WFH_offer = self.WFH_offer

        elif preferred_strategy == 'strategy_2':
            adjusted_salary = salary
            new_index = min(current_index + 1, len(WFH_LEVELS) - 1)
            adjusted_WFH_offer = WFH_LEVELS[new_index]

        elif preferred_strategy == 'lower_WFH':
            adjusted_salary = salary
            new_index = max(current_index - 1, 0)
            adjusted_WFH_offer = WFH_LEVELS[new_index]

        else:
            adjusted_salary = salary
            adjusted_WFH_offer = self.WFH_offer

        return adjusted_salary, adjusted_WFH_offer

    def choose_best_strategy(self):
        """
        Select best-performing strategy from history.
        If WFH disabled, always return 'strategy_1' (wage).
        """
        if not self.enable_wfh:
            self.learning_memory['preferred_strategy'] = 'strategy_1'
            return 'strategy_1'

        strategy_perf = self.learning_memory['strategy_performance']
        best_strategy = None
        best_success_rate = -1

        for strategy, stats in strategy_perf.items():
            attempts = stats['attempts']
            filled = stats['filled_positions']
            if attempts == 0:
                continue
            success_rate = filled / attempts
            if success_rate > best_success_rate:
                best_success_rate = success_rate
                best_strategy = strategy

        available_strategies = ['strategy_1', 'strategy_2', 'lower_WFH']
        available_weights = [0.1, 0.45, 0.45]

        # trim infeasible options
        if self.WFH_offer >= 1.0 and 'strategy_2' in available_strategies:
            idx = available_strategies.index('strategy_2')
            available_strategies.pop(idx)
            available_weights.pop(idx)

        if self.WFH_offer <= 0 and 'lower_WFH' in available_strategies:
            idx = available_strategies.index('lower_WFH')
            available_strategies.pop(idx)
            available_weights.pop(idx)

        if best_strategy not in available_strategies or best_strategy is None:
            fallback = random.choices(available_strategies, weights=available_weights, k=1)[0]
            self.learning_memory['preferred_strategy'] = fallback
            self.logger.info(f"Firm {self.name} fallback to feasible strategy: {fallback}")
            return fallback
        else:
            self.learning_memory['preferred_strategy'] = best_strategy
            self.logger.info(f"Firm {self.name} selected best strategy: {best_strategy} (Success rate: {best_success_rate:.2f})")
            return best_strategy

    # ----------------- Costs / profits -----------------

    def calculate_labor_costs(self):
        self.labor_costs = sum(worker.current_wage for worker in self.workers)
        return self.labor_costs

    def calculate_firm_profits(self, price_per_unit=137.5, cost_rate=0.01):
        """
        Calculate firm profits based on revenue, labor costs, and other costs.
        """
        # revenue & costs
        self.calculate_revenue(price_per_unit)
        self.calculate_labor_costs()
        self.other_costs = self.capital * cost_rate

        if self.revenue > 0:
            surplus = self.revenue - (self.labor_costs + self.other_costs)
            surplus_per_worker = surplus / len(self.workers) if self.workers else 0
            average_wage_per_worker = self.labor_costs / len(self.workers) if self.workers else 0
        else:
            surplus = 0
            surplus_per_worker = 0
            average_wage_per_worker = 0

        self.logger.info(
            f"Firm {self.name}, Revenue: £{self.revenue:,.2f}, Labor Costs: £{self.labor_costs:,.2f}, "
            f"Other Costs: £{self.other_costs:,.2f}, Surplus: {surplus:,.2f}, "
            f"Surplus per Worker: £{surplus_per_worker:,.2f}, WFH Offer: {self.WFH_offer}, "
            f"Average Wage Per Worker: £{average_wage_per_worker:,.2f}"
        )

        return {
            "Year": None,  # to be set by Economy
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
