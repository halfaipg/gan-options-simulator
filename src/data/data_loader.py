"""
Data loading and preprocessing module for option market data.
"""

import numpy as np
from datetime import datetime, timedelta

from .transformations import implied_vol_surface, implied_vol_to_dlv

# Grid used in Wiese et al. (2019): relative strikes and maturities in business days
PAPER_STRIKES = np.array([0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15])
PAPER_MATURITY_DAYS = np.array([20, 40, 60, 120])
DAYS_PER_YEAR = 252


def default_grid(n_strikes=8, n_maturities=4):
    """Relative strikes and maturities (in years); the paper's grid for the default sizes."""
    strikes = PAPER_STRIKES if n_strikes == 8 else np.linspace(0.80, 1.15, n_strikes)
    days = PAPER_MATURITY_DAYS if n_maturities == 4 else np.linspace(20, 120, n_maturities)
    return np.array(strikes, dtype=float), np.asarray(days, dtype=float) / DAYS_PER_YEAR


def _ar1(innovations, phi, mean=0.0):
    """AR(1) path around a (possibly time-varying) mean, started at the mean."""
    mean = np.broadcast_to(mean, innovations.shape)
    path = np.empty_like(innovations)
    level = mean[0]
    for i in range(len(innovations)):
        level = mean[i] + phi * (level - mean[i]) + innovations[i]
        path[i] = level
    return path


def simulate_implied_vols(n_samples, strikes, maturities, base_volatility=0.2, seed=None):
    """
    Simulate a daily time series of implied volatility surfaces.

    A stand-in for historical data with the qualitative features the paper
    highlights: a persistent, regime-switching level factor (calm / stressed,
    giving bimodal marginals and volatility clustering), skew and term-structure
    factors (giving strong but imperfect cross-correlations) and a small amount
    of idiosyncratic noise.

    Returns
    -------
    ndarray, shape (n_samples, n_strikes, n_maturities)
    """
    rng = np.random.default_rng(seed)
    k = np.asarray(strikes, dtype=float)[:, None]
    tau = np.asarray(maturities, dtype=float)[None, :]
    short = (tau.min() / tau) ** 0.3  # short maturities react more

    base = base_volatility * (1.0 - 0.9 * (k - 1.0) * short + 2.0 * (k - 1.0) ** 2)

    stressed = np.zeros(n_samples, dtype=bool)
    switch = rng.random(n_samples)
    for i in range(1, n_samples):
        stressed[i] = switch[i] > 0.97 if stressed[i - 1] else switch[i] < 0.006
    noise = rng.standard_normal((3, n_samples))
    level = _ar1(0.035 * np.where(stressed, 2.5, 1.0) * noise[0], 0.97, np.where(stressed, 0.5, -0.1))
    skew = _ar1(0.02 * noise[1], 0.95)
    term = _ar1(0.015 * noise[2], 0.98)
    idiosyncratic = _ar1(0.004 * rng.standard_normal((n_samples,) + base.shape), 0.5)

    log_iv = (np.log(base)
              + level[:, None, None] * short
              + skew[:, None, None] * 4.0 * (1.0 - k) * short
              + term[:, None, None] * np.log(tau / tau.mean())
              + idiosyncratic)
    return np.exp(log_iv)


class OptionDataLoader:
    """
    Class for loading and preprocessing option market data.
    """
    
    def __init__(self, symbol, start_date=None, end_date=None):
        """
        Initialize the OptionDataLoader.
        
        Parameters:
        -----------
        symbol : str
            Symbol of the underlying asset (e.g., '^STOXX50E' for EURO STOXX 50)
        start_date : str or datetime, optional
            Start date for historical data (format: 'YYYY-MM-DD')
        end_date : str or datetime, optional
            End date for historical data (format: 'YYYY-MM-DD')
        """
        self.symbol = symbol
        self.start_date = start_date or (datetime.now() - timedelta(days=365*5)).strftime('%Y-%m-%d')
        self.end_date = end_date or datetime.now().strftime('%Y-%m-%d')
        
        # Load underlying asset data
        self.underlying_data = None
        
        # Option data containers
        self.option_chains = {}
        self.option_prices = None
        self.implied_vols = None
        self.dlvs = None
        
        # Initialize grid parameters
        self.K_grid = None
        self.T_grid = None
        self.relative_K_grid = None
    
    def load_underlying_data(self):
        """
        Load historical data for the underlying asset.
        
        Returns:
        --------
        pandas.DataFrame
            Historical data for the underlying asset
        """
        import yfinance as yf
        try:
            data = yf.download(self.symbol, start=self.start_date, end=self.end_date)
            self.underlying_data = data
            print(f"Loaded {len(data)} days of data for {self.symbol}")
            return data
        except Exception as e:
            print(f"Error loading data: {e}")
            return None
    
    def fetch_option_chains(self, date=None):
        """
        Fetch option chain data for a specific date or the latest available date.
        
        Parameters:
        -----------
        date : str or datetime, optional
            Date for which to fetch option data (format: 'YYYY-MM-DD')
            
        Returns:
        --------
        dict
            Dictionary of option chains indexed by expiration date
        """
        import yfinance as yf
        ticker = yf.Ticker(self.symbol)
        
        # Get expiration dates
        try:
            expirations = ticker.options
            
            if not expirations:
                print(f"No options data available for {self.symbol}")
                return None
            
            # Fetch option chain for each expiration
            chains = {}
            for exp in expirations:
                opt = ticker.option_chain(exp)
                chains[exp] = {
                    'calls': opt.calls,
                    'puts': opt.puts
                }
            
            self.option_chains = chains
            return chains
        
        except Exception as e:
            print(f"Error fetching option chains: {e}")
            return None
    
    def process_option_data(self, risk_free_rate=0.02, price_column='lastPrice'):
        """
        Process option chains to create structured option price data.
        
        Parameters:
        -----------
        risk_free_rate : float
            Risk-free interest rate to use for calculations
        price_column : str
            Column name in the option chain data that contains prices
            
        Returns:
        --------
        tuple
            (option_prices, strike_grid, maturity_grid, option_types)
        """
        if not self.option_chains:
            print("No option chains loaded. Call fetch_option_chains() first.")
            return None
        
        if self.underlying_data is None:
            self.load_underlying_data()
        
        # Get current price of underlying
        current_price = float(np.asarray(self.underlying_data['Close'])[-1].squeeze())
        
        # Extract unique strikes and maturities
        all_strikes = set()
        all_maturities = set()
        
        for exp_date, chain in self.option_chains.items():
            # Convert expiration date to datetime
            exp_datetime = datetime.strptime(exp_date, '%Y-%m-%d')
            
            # Calculate time to maturity in years
            days_to_expiry = (exp_datetime - datetime.now()).days
            T = max(1, days_to_expiry) / 365.0  # Ensure at least 1 day
            
            all_maturities.add(T)
            
            # Extract strikes from calls
            for strike in chain['calls']['strike']:
                all_strikes.add(float(strike))
        
        # Create sorted grids
        K_grid = sorted(list(all_strikes))
        T_grid = sorted(list(all_maturities))
        
        # Initialize option price and option type matrices
        n_strikes = len(K_grid)
        n_maturities = len(T_grid)
        
        option_prices = np.zeros((n_strikes, n_maturities))
        option_types = np.full((n_strikes, n_maturities), 'call', dtype=object)
        
        # Fill the price matrix
        for i, K in enumerate(K_grid):
            for j, T in enumerate(T_grid):
                # Find the corresponding expiration date
                for exp_date, chain in self.option_chains.items():
                    exp_datetime = datetime.strptime(exp_date, '%Y-%m-%d')
                    days_to_expiry = (exp_datetime - datetime.now()).days
                    maturity = max(1, days_to_expiry) / 365.0
                    
                    if abs(maturity - T) < 1e-6:  # Close enough to be the same maturity
                        # Find the closest strike in calls
                        calls_df = chain['calls']
                        puts_df = chain['puts']
                        
                        # Determine whether to use call or put based on moneyness
                        # (typically use calls for K >= S and puts for K < S)
                        if K >= current_price:
                            # Use call option
                            option_df = calls_df
                            option_types[i, j] = 'call'
                        else:
                            # Use put option
                            option_df = puts_df
                            option_types[i, j] = 'put'
                        
                        # Find the closest strike
                        strike_idx = (option_df['strike'] - K).abs().idxmin()
                        price = option_df.loc[strike_idx, price_column]
                        
                        option_prices[i, j] = price
                        break
        
        # Store the results
        self.option_prices = option_prices
        self.K_grid = np.array(K_grid)
        self.T_grid = np.array(T_grid)
        
        # Calculate relative strikes (K/S)
        self.relative_K_grid = np.array([K / current_price for K in K_grid])
        
        return option_prices, self.K_grid, self.T_grid, option_types
    
    def create_synthetic_data(self, n_samples=2257, n_strikes=8, n_maturities=4,
                              base_volatility=0.2, seed=None):
        """
        Create a synthetic history of option surfaces when market data is not available.

        Returns
        -------
        tuple
            (implied_vols, dlvs, relative_strikes, maturities) where the surfaces
            have shape (n_samples, n_strikes, n_maturities)
        """
        strikes, maturities = default_grid(n_strikes, n_maturities)
        self.implied_vols = simulate_implied_vols(n_samples, strikes, maturities, base_volatility, seed)
        self.dlvs = implied_vol_to_dlv(self.implied_vols, strikes, maturities)
        self.relative_K_grid = strikes
        self.K_grid = strikes
        self.T_grid = maturities
        return self.implied_vols, self.dlvs, strikes, maturities

    def calculate_implied_volatilities(self, risk_free_rate=0.02):
        """
        Calculate implied volatilities from option prices.
        
        Parameters:
        -----------
        risk_free_rate : float
            Risk-free interest rate to use for calculations
            
        Returns:
        --------
        ndarray
            Implied volatility surface
        """
        if self.option_prices is None:
            print("No option prices available. Process option data first.")
            return None
        
        # Get current price of underlying
        if self.underlying_data is not None:
            current_price = float(np.asarray(self.underlying_data['Close'])[-1].squeeze())
        else:
            current_price = 100.0  # Default for synthetic data
        
        # Create option types matrix (assuming calls for K >= S, puts for K < S)
        option_types = np.full_like(self.option_prices, 'call', dtype=object)
        for i, K in enumerate(self.K_grid):
            for j in range(len(self.T_grid)):
                if K < current_price:
                    option_types[i, j] = 'put'
        
        implied_vols = implied_vol_surface(
            self.option_prices, current_price, self.K_grid, self.T_grid, risk_free_rate, option_types
        )
        
        self.implied_vols = implied_vols
        return implied_vols
    
    def calculate_dlvs(self, risk_free_rate=0.02, relative_strikes=None):
        """
        Calculate discrete local volatilities (DLVs) from the implied volatility snapshot.

        Implied volatilities are interpolated in strike onto a common grid of
        relative strikes K/F, where F is the forward of each maturity, and
        converted with :func:`implied_vol_to_dlv`.

        Parameters:
        -----------
        risk_free_rate : float
            Risk-free interest rate used for the forward
        relative_strikes : array-like, optional
            Relative strike grid (defaults to the grid used in the paper)

        Returns:
        --------
        ndarray
            DLV surface with shape (len(relative_strikes), n_maturities)
        """
        if self.implied_vols is None:
            self.calculate_implied_volatilities(risk_free_rate)

        if self.underlying_data is not None:
            current_price = float(np.asarray(self.underlying_data['Close'])[-1].squeeze())
        else:
            current_price = 100.0

        relative_strikes = PAPER_STRIKES if relative_strikes is None else np.asarray(relative_strikes, dtype=float)
        implied_vols = np.empty((len(relative_strikes), len(self.T_grid)))
        for j, T in enumerate(self.T_grid):
            quoted = np.isfinite(self.implied_vols[:, j])
            if quoted.sum() < 2:
                raise ValueError(f"not enough valid implied volatilities for maturity {T:.3f}")
            forward = current_price * np.exp(risk_free_rate * T)
            implied_vols[:, j] = np.interp(relative_strikes, self.K_grid[quoted] / forward,
                                           self.implied_vols[quoted, j])

        self.relative_K_grid = relative_strikes
        self.dlvs = implied_vol_to_dlv(implied_vols, relative_strikes, self.T_grid)
        return self.dlvs

    def save_data(self, filename):
        """
        Save processed data to a file.
        
        Parameters:
        -----------
        filename : str
            Filename to save data to
        """
        data = {
            'option_prices': self.option_prices,
            'implied_vols': self.implied_vols,
            'dlvs': self.dlvs,
            'K_grid': self.K_grid,
            'T_grid': self.T_grid,
            'relative_K_grid': self.relative_K_grid
        }
        
        np.savez(filename, **data)
        print(f"Data saved to {filename}")
    
    def load_saved_data(self, filename):
        """
        Load processed data from a file.
        
        Parameters:
        -----------
        filename : str
            Filename to load data from
            
        Returns:
        --------
        bool
            True if data was loaded successfully, False otherwise
        """
        try:
            data = np.load(filename)
            
            self.option_prices = data['option_prices']
            self.implied_vols = data['implied_vols']
            self.dlvs = data['dlvs']
            self.K_grid = data['K_grid']
            self.T_grid = data['T_grid']
            self.relative_K_grid = data['relative_K_grid']
            
            print(f"Data loaded from {filename}")
            return True
        
        except Exception as e:
            print(f"Error loading data: {e}")
            return False 