import numpy as np
import pandas as pd
import json
import random
import csv
import math
import os
import time
from collections import defaultdict
import heapq
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import logging
from logging import FileHandler
from loggerslr import initialize_logger, initialize_data_logger

# Job Board Class
class Job_Board:
    def __init__(self, economy):
        self.firms = economy.firms  # Reference to all firms in the economy
        self.job_board = []  # List to store collected job ads
        self.worker_visibility = {}  # Dictionary to track which workers can see which job ads
        self.economy = economy
        self.random_instance = economy.random_instance

        self.logger = initialize_logger(
            logger_name='Board',
            log_dir=os.path.join(os.getcwd(), "output", "JobBoard"),
            log_filename='job_board.txt',

        )
    def collect_job_advertisements(self):
        """
        Collect job advertisements from all firms and store them in the job board.
        """
        self.job_board = []  # Clear old job ads
        for firm in self.firms:
            firm_ads = firm.job_ads # Collect existing job ads
            self.job_board.extend(firm_ads)  # Extend the list of job ads

        self.logger.info(f"Collected {len(self.job_board)} job advertisements.")
        return self.job_board

    def assign_random_jobs_to_workers(self, workers):
        """
        Randomly assign a subset of job ads to each worker (employed and unemployed),
        with optional logging for detailed visibility.
        """
        total_jobs = len(self.job_board)
        if total_jobs == 0:
           self.logger.warning("No job advertisements to assign.")
           return

        # Pre-compute visibility percentages for all workers
        visibility_percentages = [self.random_instance.uniform(0.99, 1) for _ in range(len(workers))]
        self.logger.info(f"Assigning job ads to {len(workers)} workers. Total job ads: {total_jobs}")

        job_to_worker_visibility = defaultdict(list)

        for worker, percentage in zip(workers, visibility_percentages):
            num_jobs_visible = max(1, int(total_jobs * percentage))

            #ensure that we dont sample more jobs than available
            if num_jobs_visible >= total_jobs:
              visible_jobs = self.job_board[:]
            else:
               visible_jobs = self.random_instance.sample(self.job_board, num_jobs_visible)

            #reset previous job list before assigning new ones
            worker.initial_jobs_to_consider = visible_jobs
            self.worker_visibility[worker.id] = visible_jobs


            # Track job visibility
            for job in visible_jobs:
                job_to_worker_visibility[(job['firm_id'], job['position_level'])].append(worker.id)

        # Optional detailed log
        for (firm_id, position_level), visible_workers in job_to_worker_visibility.items():
            self.logger.info(
               f"Job at Firm {firm_id}, Position {position_level} is visible to {len(visible_workers)} workers."
             )

        self.logger.info(f"Completed assigning jobs to {len(workers)} workers.")