import argparse
import json
import sys
from datetime import datetime, date
from typing import Optional

# --- RICH IMPORTS ---
try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.text import Text
    from rich.layout import Layout
    from rich import box
except ImportError:
    print("Error: This script requires the 'rich' library.")
    print("Please run: pip install rich")
    sys.exit(1)

from src.prob_engine import MarketInputs, SimulationConfig, analytical_gbm, simulate_gbm, validate_inputs

# -----------------------------------------------------------------------------
# 3. Helpers
# -----------------------------------------------------------------------------

def parse_date_str(date_str: str) -> date:
    """Parses dates like '09 Feb 2026' or '9 jan 2025'."""
    fmt = "%d %b %Y"
    try:
        # Title case handles 'feb' -> 'Feb' automatically
        return datetime.strptime(date_str.strip().title(), fmt).date()
    except ValueError:
        raise ValueError(f"Date format must be 'DD Mon YYYY' (e.g., '09 Feb 2026'). Got: {date_str}")

def calculate_time_years(start_str: Optional[str], expiry_str: str) -> float:
    expiry = parse_date_str(expiry_str)
    
    if start_str:
        start = parse_date_str(start_str)
    else:
        start = date.today()
        
    delta = (expiry - start).days
    return delta / 365.25 if delta > 0 else 0.0

def load_config(path):
    with open(path, 'r') as f: return json.load(f)

def create_template(path):
    template = {
        "stock_symbol": "NFLX",
        "current_price": 82.2,
        "target_price": 90.0,
        "start_date": "09 Feb 2026",
        "expiration_date": "13 Feb 2026",
        "model_mode": "REAL_WORLD", 
        "capm_settings": {"beta": 1.71, "market_return_percent": 10.0},
        "volatility_annualized_percent": 38.0,
        "risk_free_rate_percent": 4.0,
        "dividend_yield_percent": 0.0,
        "simulation_settings": {"n_paths": 100000, "n_steps_per_day": 7, "seed": 42}
    }
    with open(path, 'w') as f: json.dump(template, f, indent=4)

# -----------------------------------------------------------------------------
# 4. Rich Display Logic
# -----------------------------------------------------------------------------

def display_dashboard(config, params: MarketInputs, an_res, mc_res, T):
    console = Console()
    
    # 1. Header with Symbol and Time
    symbol_text = Text(f"{config.get('stock_symbol', 'UNK')} ANALYSIS", style="bold white on blue", justify="center")
    
    # 2. Scenario Table
    scenario_table = Table(box=box.SIMPLE_HEAVY, show_header=False)
    scenario_table.add_column("Metric", style="cyan")
    scenario_table.add_column("Value", style="bold white")
    
    scenario_table.add_row("Current Price", f"${params.S0:,.2f}")
    scenario_table.add_row("Target Price", f"${params.K:,.2f}")
    scenario_table.add_row("Time Horizon", f"{T*365.25:.1f} days ({T:.4f} yrs)")
    scenario_table.add_row("Start Date", config.get('start_date', 'Today'))
    scenario_table.add_row("Expiry Date", config.get('expiration_date'))

    # 3. Model Inputs Table
    model_table = Table(box=box.SIMPLE_HEAVY, show_header=False)
    model_table.add_column("Metric", style="magenta")
    model_table.add_column("Value", style="bold white")
    
    model_table.add_row("Volatility (IV)", f"{params.sigma:.2%}")
    model_table.add_row("Annual Drift", f"{params.get_drift():.2%} / yr")
    model_table.add_row("Risk Free Rate", f"{params.r:.2%}")
    model_table.add_row("Simulated Paths", f"{mc_res.diagnostics['n_paths']:,}")
    model_table.add_row("Random Seed", f"{mc_res.diagnostics['seed']}")

    # 4. Results Table (The Main Event)
    results_table = Table(title="Probability: Finish > Target @ Expiry", box=box.ROUNDED)
    results_table.add_column("Method", justify="center", style="yellow")
    results_table.add_column("Probability", justify="center", style="bold green")
    results_table.add_column("95% CI", justify="center", style="white")

    results_table.add_row("Analytical (Exact)", f"{an_res.finish_above:.2%}", "n/a")
    results_table.add_row(
        "Monte Carlo (Sim)",
        f"{mc_res.finish.value:.2%}",
        f"[{mc_res.finish.ci_low:.2%}, {mc_res.finish.ci_high:.2%}]",
    )
    
    # 5. Barrier Table (Secondary Info)
    touch_table = Table(title="Probability: Touch Target (Anytime)", box=box.ROUNDED)
    touch_table.add_column("Method", justify="center", style="yellow")
    touch_table.add_column("Probability", justify="center", style="green")
    touch_table.add_column("95% CI", justify="center", style="white")
    touch_table.add_row("Analytical (Exact)", f"{an_res.touch_anytime:.2%}", "n/a")
    touch_table.add_row(
        "Monte Carlo (Sim)",
        f"{mc_res.touch.value:.2%}",
        f"[{mc_res.touch.ci_low:.2%}, {mc_res.touch.ci_high:.2%}]",
    )

    diag_table = Table(title="Simulation Diagnostics", box=box.ROUNDED)
    diag_table.add_column("Metric", style="cyan")
    diag_table.add_column("Value", style="bold white")
    diag_table.add_row("Total Steps", f"{mc_res.diagnostics['total_steps']:,}")
    diag_table.add_row("Touch Discrete", f"{mc_res.diagnostics['touch_discrete']:.2%}")
    diag_table.add_row("Bridge Adjustment", f"{mc_res.diagnostics['touch_bias_adjustment']:.2%}")
    diag_table.add_row("Finish SE", f"{mc_res.finish.std_error:.4%}")
    diag_table.add_row("Touch SE", f"{mc_res.touch.std_error:.4%}")

    # Assemble Layout
    console.print("\n")
    console.print(Panel(symbol_text, border_style="blue"))
    
    grid = Table.grid(expand=True, padding=(0, 2))
    grid.add_column(ratio=1)
    grid.add_column(ratio=1)
    
    grid.add_row(
        Panel(scenario_table, title="Scenario", border_style="cyan"),
        Panel(model_table, title="Model Assumptions", border_style="magenta")
    )
    console.print(grid)
    
    console.print(Panel(results_table, border_style="green", padding=(1, 2)))
    console.print(touch_table)
    console.print(diag_table)
    console.print("\n")

# -----------------------------------------------------------------------------
# 5. Main Execution
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", nargs="?", default="config.json")
    args = parser.parse_args()

    try:
        config = load_config(args.config)
    except FileNotFoundError:
        create_template(args.config)
        print("Config created. Edit percentages and dates (Format: 09 Feb 2026) and run again.")
        return

    try:
        # Conversion
        rf_dec = config['risk_free_rate_percent'] / 100.0
        vol_dec = config['volatility_annualized_percent'] / 100.0
        div_dec = config.get('dividend_yield_percent', 0.0) / 100.0
        
        capm_cfg = config.get('capm_settings', {})
        rm_dec = capm_cfg.get('market_return_percent', 8.0) / 100.0
        beta = capm_cfg.get('beta', 1.0)

        # CAPM & Params
        mu = rf_dec + beta * (rm_dec - rf_dec)
        drift_rf = rf_dec - div_dec
        drift_mu = mu - div_dec
        start_str = config.get("start_date")
        T = calculate_time_years(start_str, config["expiration_date"])
        mode_raw = str(config.get("model_mode", "REAL_WORLD")).upper()
        mode = "RISK_NEUTRAL" if "RISK_NEUTRAL" in mode_raw else "REAL_WORLD"
        
        params = MarketInputs(
            S0=config['current_price'],
            K=config['target_price'],
            T=T,
            r=drift_rf,
            mu=drift_mu,
            sigma=vol_dec,
            mode=mode,
        )

        s = config.get('simulation_settings', {})
        sim_cfg = SimulationConfig(
            n_paths=int(s.get('n_paths', 100000)),
            steps_per_day=int(s.get('n_steps_per_day', 7)),
            seed=int(s.get('seed', 42)),
            sample_paths=100,
        )

        validate_inputs(params, sim_cfg)
        an_res = analytical_gbm(params)
        mc_res = simulate_gbm(params, sim_cfg, use_bridge=True)

        # Render Dashboard
        display_dashboard(config, params, an_res, mc_res, T)

        finish_diff = abs(mc_res.finish.value - an_res.finish_above)
        finish_threshold = max(2.0 * mc_res.finish.std_error, 0.02)
        if finish_diff > finish_threshold:
            print(
                f"Warning: finish discrepancy {finish_diff:.2%} exceeds threshold {finish_threshold:.2%}."
            )

        touch_diff = abs(mc_res.touch.value - an_res.touch_anytime)
        touch_threshold = max(2.0 * mc_res.touch.std_error, 0.02)
        if touch_diff > touch_threshold:
            print(
                f"Warning: touch discrepancy {touch_diff:.2%} exceeds threshold {touch_threshold:.2%}."
            )

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
