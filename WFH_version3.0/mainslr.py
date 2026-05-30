
import  matplotlib
matplotlib.use('Agg')
import tkinter as tk
from tkinter import ttk
from tkinter import simpledialog
from economyslr import Economy  # Import your Economy class
from montecarlorunnerslr import MonteCarloRunner  # Import your MonteCarloRunner class
import os
import sys 
import numpy as np
import tkinter.messagebox as messagebox

class EconomyGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Economy Simulation Software")
        self.root.geometry("800x600")
        self.root.configure(bg="#7e9c92")
        self.root.protocol("WM_DELETE_WINDOW", self.force_exit_on_close)

        total_cycles = 2
        self.economy = Economy(cycles=total_cycles, total_cycles=total_cycles)
        self.economy.gui = self

        # **Title Label**
        title_label = tk.Label(root, text="Economy Simulation", font=("Palatino", 18, "bold"), bg="#f4f4f4", fg="#222")
        title_label.pack(pady=10)

        # **Main Frame**
        main_frame = tk.Frame(root, bg="#7e9c92")
        main_frame.pack(fill="both", expand=True)

        # **Left Panel (Buttons)**
        left_frame = tk.Frame(main_frame, bg="#7e9c92")
        left_frame.pack(side="left", padx=20, pady=10)

        button_font = ("Palatino", 12, "bold")
        button_bg = "#005f73"
        button_fg = "#332f2f"

        buttons = [
            ("Run Simulation", self.prepare_and_run_simulation),
            ("List of Workers", self.show_all_workers),  
            ("List of Firms", self.show_all_firms),  
            ("Exit", self.exit_application),
            ("Monte Carlo Simulation", self.run_monte_carlo)

        ]

        for text, command in buttons:
            tk.Button(left_frame, text=text, command=command, font=button_font, 
                      bg=button_bg, fg=button_fg, width=25, height=1).pack(pady=3)

        # **Search Frame**
        search_frame = tk.Frame(left_frame, bg="#7e9c92")
        search_frame.pack(pady=5)

        # **Worker Lookup**
        tk.Label(search_frame, text="Worker ID:", font=("Palatino", 12), bg="#7e9c92").grid(row=0, column=0, padx=5)
        self.worker_id_entry = tk.Entry(search_frame, font=("Palatino", 12), width=10)
        self.worker_id_entry.grid(row=0, column=1, padx=5)

        tk.Button(search_frame, text="Look Up Worker", font=("Palatino", 12), 
                  bg="#0a9396", fg="black", command=self.lookup_worker).grid(row=0, column=2, padx=5)

        # **Firm Lookup**
        tk.Label(search_frame, text="Firm ID:", font=("Palatino", 12), bg="#7e9c92").grid(row=1, column=0, padx=5)
        self.firm_id_entry = tk.Entry(search_frame, font=("Palatino", 12), width=10)
        self.firm_id_entry.grid(row=1, column=1, padx=5)

        tk.Button(search_frame, text="Look Up Firm", font=("Palatino", 12), 
                  bg="#0a9396", fg="black", command=self.lookup_firm).grid(row=1, column=2, padx=5)

        # **Right Console for Logs**
        right_frame = tk.Frame(main_frame, bg="black")
        right_frame.pack(side="right", fill="both", expand=True, padx=10, pady=10)

        self.console_text = tk.Text(right_frame, font=("Palatino", 12), wrap="word", 
                                    bg="black", fg="white", padx=10, pady=10, height=15)
        self.console_text.pack(fill="both", expand=True)

        self.economy.console_text = self.console_text
 

    def force_exit_on_close(self):
        self.root.destroy()
        sys.exit(0)

    def close_application(self, popup):
        import sys
        popup.destroy()  # Close the popup
        self.root.destroy()
        sys.exit(0)  # Exit the application
 
    def exit_application(self):
        exit_popup = tk.Toplevel(self.root)
        exit_popup.title("Exit Confirmation")
        exit_popup.geometry("300x150")
        exit_popup.configure(bg="#7e9c92")
        exit_label = tk.Label(exit_popup, text="Are you sure you want to exit?",
                                font=("Palatino", 12), bg="#7e9c92")
        exit_label.pack(pady=10)
        exit_button_frame = tk.Frame(exit_popup, bg="#7e9c92")
        exit_button_frame.pack(pady=10)
        yes_button = tk.Button(exit_button_frame, text="Yes", font=("Palatino", 12),
                                 bg="#005f73", fg="#332f2f", command=lambda: self.close_application(exit_popup))
        yes_button.pack(side="left", padx=5)
        no_button = tk.Button(exit_button_frame, text="No", font=("Palatino", 12),
                                 bg="#005f73", fg="#332f2f", command=exit_popup.destroy)
        no_button.pack(side="left", padx=5)
        exit_popup.protocol("WM_DELETE_WINDOW", lambda: self.close_application(exit_popup))
        exit_popup.transient(self.root)  # Set the popup as a transient window
        exit_popup.grab_set()  # Make the popup modal
        exit_popup.focus_set()  # Set focus to the popup
        exit_popup.wait_window()  # Wait for the popup to close

    def show_all_workers(self):
        worker_window = tk.Toplevel(self.root)
        worker_window.title("All Workers")

        search_entry = tk.Entry(worker_window, font=("Palatino", 12), width=30)
        search_entry.pack(pady=5)
        
        text = tk.Text(worker_window, wrap="word", width=60, height=20)
        text.pack(padx=10, pady=10)

        def update_worker_list(*args):
            search_term = search_entry.get().strip().lower()
            text.delete("1.0", tk.END)
            for worker in self.economy.unemployed_workers + [w for firm in self.economy.firms for w in firm.workers]:
                worker_info = f"Worker ID: {worker.id}, Firm: {worker.current_firm}, Experience: {worker.experience} yrs\n"
                if search_term in worker.id.lower() or search_term in worker.current_firm.lower():
                    text.insert(tk.END, worker_info)

        search_entry.bind("<KeyRelease>", update_worker_list)
        update_worker_list()

  
    def show_all_firms(self):
        firm_window = tk.Toplevel(self.root)
        firm_window.title("All Firms")

        search_entry = tk.Entry(firm_window, font=("Palatino", 12), width=30)
        search_entry.pack(pady=5)
        
        text = tk.Text(firm_window, wrap="word", width=60, height=20)
        text.pack(padx=10, pady=10)

        def update_firm_list(*args):
            search_term = search_entry.get().strip().lower()
            text.delete("1.0", tk.END)
            for firm in self.economy.firms:
                firm_info = f"Firm ID: {firm.id}, Name: {firm.name}, Employees: {len(firm.workers)}\n"
                if search_term in str(firm.id).lower() or search_term in firm.name.lower():
                    text.insert(tk.END, firm_info)

        search_entry.bind("<KeyRelease>", update_firm_list)
        update_firm_list()

    
    def display_strategy_summary_table(self, df):
        """
        Display a Tkinter window with the strategy summary table.
        """
        table_window = tk.Toplevel(self.root)
        table_window.title("Final Strategy Summary by Firm Size")
        table_window.geometry("600x300")

        tree = ttk.Treeview(table_window, columns=list(df.columns), show="headings")
        for col in df.columns:
           tree.heading(col, text=col)
           tree.column(col, anchor="center", width=150)

        for _, row in df.iterrows():
            tree.insert("", "end", values=list(row))

        tree.pack(expand=True, fill="both")
 
    
    def prepare_and_run_simulation(self):
        self.economy.create_micro_firms()
        self.economy.create_large_firm()
        self.economy.create_medium_firms()
        self.economy.create_small_firms()
        self.economy.create_unemployed_force()

        self.console_text.insert(tk.END, "✅ All firms and unemployed workers created.\n")
        self.console_text.insert(tk.END, "▶️ Starting simulation...\n")

        self.economy.run_simulation()

    
    def run_monte_carlo(self):
        # Prompt user for number of simulations
        num_runs = simpledialog.askinteger("Monte Carlo Setup", "Enter number of simulations (e.g., 100):", minvalue=1)
        if num_runs is None:
              messagebox.showinfo("Cancelled", "Monte Carlo setup was cancelled.")
              return

        # Prompt user for number of cycles per simulation
        num_cycles = simpledialog.askinteger("Monte Carlo Setup", "Enter number of cycles per simulation (e.g., 10):", minvalue=1)
        if num_cycles is None:
              messagebox.showinfo("Cancelled", "Monte Carlo setup was cancelled.")
              return

        try:
            mc_runner = MonteCarloRunner(num_simulations=num_runs, cycles=num_cycles, gui_reference=self)
            mc_runner.run_simulations()

            messagebox.showinfo("Monte Carlo Simulation", f"✅ Monte Carlo simulation completed successfully!\nRuns: {num_runs}, Cycles: {num_cycles}")
        except Exception as e:
            messagebox.showerror("Error", f"❌ Monte Carlo simulation failed:\n{str(e)}")

    def display_WFH_distribution_table(self, firm_counts, worker_counts):
        window = tk.Toplevel()
        window.title("WFH Strategy Preference Distribution")
        window.geometry("1000x500")

        notebook = ttk.Notebook(window)
        notebook.pack(expand=True, fill="both")

        def add_table(tab_name, data):
            frame = ttk.Frame(notebook)
            notebook.add(frame, text=tab_name)

            columns = ["Group", "WFH 0.0", "0.35", "0.75", "1.0"]
            tree = ttk.Treeview(frame, columns=columns, show="headings")
            for col in columns:
                 tree.heading(col, text=col)
                 tree.column(col, width=100)

            for group, counts in data.items():
                row = [
                     group,
                     counts.get(0, 0),
                     counts.get(0.35, 0),
                     counts.get(0.75, 0),
                     counts.get(1.0, 0),
                 ]
                tree.insert("", "end", values=row)

            tree.pack(expand=True, fill="both")

        add_table("Firms by Size", firm_counts)
        add_table("Workers by Experience", worker_counts)

    def lookup_worker(self):
        worker_id = self.worker_id_entry.get().strip()
        if not worker_id:
            self.console_text.insert(tk.END, "⚠️ Enter a worker ID!\n")
            return

        worker = self.economy.get_worker_by_id(worker_id, cycle=None)
        if worker:
            self.console_text.insert(tk.END, f"\n✅ Worker {worker.id} found!\n")
            self.console_text.insert(tk.END, f"  - Job: {worker.current_firm}\n")
            self.console_text.insert(tk.END, f"  - Wage: {worker.current_wage}\n")
            self.console_text.insert(tk.END, f"  - Experience: {worker.experience}\n")
        else:
            self.console_text.insert(tk.END, "❌ Worker not found!\n")

    # ✅ **Look-up Firm Without Showing Full List**
    def lookup_firm(self):
        firm_id = self.firm_id_entry.get().strip()
        if not firm_id:
            self.console_text.insert(tk.END, "⚠️ Enter a firm ID!\n")
            return

        firm = self.economy.get_firm_by_id(firm_id)
        if firm:
            self.console_text.insert(tk.END, f"\n✅ Firm {firm.name} found!\n")
            self.console_text.insert(tk.END, f"  - Employees: {len(firm.workers)}\n")
            self.console_text.insert(tk.END, f"  - Capital: {firm.capital}\n")
            self.console_text.insert(tk.END, f" - WFH Offer: {firm.WFH_offer}\n")
        else:
            self.console_text.insert(tk.END, "❌ Firm not found!\n")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Economy Simulation Launcher")
    parser.add_argument("--nogui", action="store_true", help="Run without GUI window")
    parser.add_argument("--normal", action="store_true", help="Run the standard simulation")
    parser.add_argument("--montecarlo", action="store_true", help="Run Monte Carlo simulation")
    parser.add_argument("--cycles", type=int, default=10, help="Number of cycles per simulation")
    parser.add_argument("--runs", type=int, default=100, help="Number of Monte Carlo runs (only used with --montecarlo)")
    parser.add_argument("--seedlist", nargs="+", type=int, help=" List of seeds, one for each cycle")
    args = parser.parse_args()

    if args.seedlist: 
        seeds_to_use = args.seedlist # Use the first seed for the Economy class
    else: 
        seeds_to_use = [np.random.randint(1, 1_000_000) for _ in range(args.runs if args.montecarlo else 1)]
        print(f"Running standard simulation wiht seed {seeds_to_use[0]}")
    
    os.makedirs("output", exist_ok=True)
    with open(os.path.join("output", "seeds_used.txt"), "w") as f:
        for s in seeds_to_use:
            f.write(str(s) + "\n")


    if args.nogui:
        
        if args.normal:
            print("🟢 Running normal simulation in headless mode...")
            economy = Economy(cycles=args.cycles, total_cycles=args.cycles, seed=seeds_to_use[0],  gui=None)
            economy.headless = True
            economy.create_micro_firms()
            economy.create_small_firms()
            economy.create_medium_firms()
            economy.create_large_firm()
            economy.create_unemployed_force()
            economy.run_simulation()
            print("✅ Normal simulation completed.")
        elif args.montecarlo:
            print(f"🧪 Running Monte Carlo simulation with {args.runs} runs × {args.cycles} cycles...")
            runner = MonteCarloRunner(num_simulations=args.runs, cycle_seeds=seeds_to_use, cycles=args.cycles)
            runner.run_simulations()
            print("✅ Monte Carlo simulation completed.")
        else:
            print("⚠️ You specified --nogui but didn't select --normal or --montecarlo.")
    else:
        root = tk.Tk()
        app = EconomyGUI(root)
        root.mainloop()
