import random
import os
from collections import defaultdict
from config import ENABLE_WFH
from logger import initialize_logger

# Job Board Class (HEADLESS / TERMINAL-ONLY)
class Job_Board:
    def __init__(self, economy):
        self.enable_wfh = bool(ENABLE_WFH)

        self.economy = economy
        self.firms = economy.firms                 # reference to all firms in the economy
        self.job_board = []                        # collected (normalized) job ads
        self.worker_visibility = {}                # which workers can see which ads

        self.logger = initialize_logger(
            logger_name='JobBoard',
            log_dir=os.path.join(os.getcwd(), "output"),
            log_filename='job_board.txt',
        )

    def _normalize_wfh_fields(self, ad: dict) -> dict:
        """
        Ensure WFH keys exist and are neutral (0.0) when WFH is disabled.
        Keep schema stable to avoid breaking downstream code/CSV headers.
        """
        if not self.enable_wfh:
            ad['WFH_offer'] = 0.0
            ad['WFH_intensity'] = 0.0
        else:
            # if enabled but keys missing, add defaults for robustness
            ad.setdefault('WFH_offer', 0.0)
            ad.setdefault('WFH_intensity', ad.get('WFH_offer', 0.0))
        return ad

    def collect_job_advertisements(self):
        """
        Collect job advertisements from all firms and store them in the job board.
        Returns a list of normalized ads (for CSV/pipeline stability).
        """
        self.job_board = []  # clear old job ads
        for firm in self.firms:
            # copy & normalize firm ads
            normalized_ads = [self._normalize_wfh_fields(dict(ad)) for ad in getattr(firm, 'job_ads', [])]
            self.job_board.extend(normalized_ads)

        self.logger.info(f"Collected {len(self.job_board)} job advertisements.")
        return self.job_board

    def assign_random_jobs_to_workers(self, workers):
        """
        Randomly assign a subset of job ads to each worker (employed and unemployed).
        Uses per-worker visibility percentage in [0.8, 0.95].
        """
        total_jobs = len(self.job_board)
        if total_jobs == 0:
            self.logger.warning("No job advertisements to assign.")
            return

        self.logger.info(f"Assigning job ads to {len(workers)} workers. Total job ads: {total_jobs}")

        # Pre-compute visibility percentages for all workers
        visibility_percentages = [random.uniform(0.8, 0.95) for _ in range(len(workers))]

        # Track which ads are visible to which workers (for debugging/analysis)
        job_to_worker_visibility = defaultdict(list)

        for worker, percentage in zip(workers, visibility_percentages):
            num_jobs_visible = max(1, int(total_jobs * percentage))

            # Ensure we don't sample more jobs than available
            if num_jobs_visible >= total_jobs:
                visible_jobs = list(self.job_board)
            else:
                visible_jobs = random.sample(self.job_board, num_jobs_visible)

            # Reset previous list before assigning new ones
            worker.initial_jobs_to_consider = visible_jobs
            self.worker_visibility[worker.id] = visible_jobs

            # Track job visibility (by firm+level for compactness)
            for job in visible_jobs:
                job_to_worker_visibility[(job['firm_id'], job['position_level'])].append(worker.id)

        # Optional consolidated log
        for (firm_id, position_level), visible_workers in job_to_worker_visibility.items():
            self.logger.info(
                f"Job at Firm {firm_id}, Position {position_level} visible to {len(visible_workers)} workers."
            )

        self.logger.info(f"Completed assigning jobs to {len(workers)} workers.")
