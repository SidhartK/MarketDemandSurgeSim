"""Market Demand Surge Simulator – Core Engine

Pure simulation logic with no UI dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def logit(p: float) -> float:
    p = np.clip(p, 1e-15, 1.0 - 1e-15)
    return float(np.log(p / (1.0 - p)))


def generate_ci(
    ref_logit: float, mu: float, sigma: float, rng: np.random.Generator
) -> Tuple[float, float]:
    """Return *(ci_lo_logit, ci_hi_logit)* centred on *ref_logit*.

    Each half-width is drawn independently via ``abs(Normal(mu, sigma))``,
    guaranteeing ``ci_lo <= ref <= ci_hi``.
    """
    ci_hi_logit = ref_logit + abs(rng.normal(mu, sigma))
    ci_lo_logit = ref_logit - abs(rng.normal(mu, sigma))
    return ci_lo_logit, ci_hi_logit


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SimConfig:
    ground_truth_logit: float = 0.0
    n_sharps: int = 10
    sharp_to_square_ratio: float = 0.5
    ci_half_width_mu: float = 1.0
    sharp_noise_std: float = 0.3
    square_noise_std: float = 1.5
    exchange_method: str = "A"       # "A" (static) or "B" (noisy logit)
    method_b_noise_std: float = 0.1
    bias_value: float = 0.0
    bias_pct: float = 0.0           # proportion in [0, 1]
    random_seed: int = 42


@dataclass
class Trade:
    timestamp: int
    trader_type: str      # "sharp" | "square"
    trader_id: int
    side: str             # "buy" | "sell"
    price: float
    ground_truth_price: float
    exchange_bid: float   # bid quoted at time of trade
    exchange_ask: float   # ask quoted at time of trade


@dataclass
class Sharp:
    id: int
    ci_lo_price: float
    ci_hi_price: float
    filled: bool = False


# ---------------------------------------------------------------------------
# Exchange
# ---------------------------------------------------------------------------

class Exchange:
    """Tracks bid/ask and implements pricing for Methods A and B."""

    def __init__(self, config: SimConfig, rng: np.random.Generator) -> None:
        self.method = config.exchange_method
        self._method_b_noise_std = config.method_b_noise_std
        self._rng = rng

        # Exchange CI uses the same SNR as sharps
        ci_lo_logit, ci_hi_logit = generate_ci(
            config.ground_truth_logit,
            config.ci_half_width_mu,
            config.sharp_noise_std,
            rng,
        )

        if self.method == "A":
            self.bid: float = float(sigmoid(ci_lo_logit))
            self.ask: float = float(sigmoid(ci_hi_logit))
        else:
            self.base_bid_logit: float = ci_lo_logit
            self.base_ask_logit: float = ci_hi_logit

    def get_prices_for_trader(self) -> Tuple[float, float]:
        """Return *(bid, ask)* as seen by the next incoming trader.

        Method A returns static prices.  Method B adds independent noise in
        logit space on every call, producing a random walk.
        """
        if self.method == "A":
            return self.bid, self.ask

        bid = float(sigmoid(
            self.base_bid_logit + self._rng.normal(0, self._method_b_noise_std)
        ))
        ask = float(sigmoid(
            self.base_ask_logit + self._rng.normal(0, self._method_b_noise_std)
        ))
        return bid, ask

    def update_after_trade(self, side: str, price: float) -> None:
        """Adjust prices after a trade executes at *price*.

        Method A: set the consumed side to *price* (effectively a no-op since
        the trade executed at the existing quote).
        Method B: update the base logit on the consumed side to ``logit(price)``,
        shifting the random-walk anchor.
        """
        if self.method == "A":
            if side == "buy":
                self.ask = price
            else:
                self.bid = price
        else:
            if side == "buy":
                self.base_ask_logit = logit(price)
            else:
                self.base_bid_logit = logit(price)


# ---------------------------------------------------------------------------
# P&L computation
# ---------------------------------------------------------------------------

@dataclass
class GroupPnL:
    group: str
    realized_pnl: float = 0.0
    mark_to_market_pnl: float = 0.0
    net_position: int = 0
    n_buys: int = 0
    n_sells: int = 0


def compute_pnl(trades: List[Trade]) -> dict[str, GroupPnL]:
    """Compute per-group P&L.  MTM and realized P&L each sum to zero."""
    groups: dict[str, GroupPnL] = {
        "exchange": GroupPnL("exchange"),
        "sharps": GroupPnL("sharps"),
        "squares": GroupPnL("squares"),
    }

    for t in trades:
        tg = groups["sharps" if t.trader_type == "sharp" else "squares"]
        ex = groups["exchange"]

        if t.side == "buy":
            tg.realized_pnl -= t.price
            tg.mark_to_market_pnl += t.ground_truth_price - t.price
            tg.net_position += 1
            tg.n_buys += 1
            # Exchange is the counterparty (sells)
            ex.realized_pnl += t.price
            ex.mark_to_market_pnl += t.price - t.ground_truth_price
            ex.net_position -= 1
            ex.n_sells += 1
        else:
            tg.realized_pnl += t.price
            tg.mark_to_market_pnl += t.price - t.ground_truth_price
            tg.net_position -= 1
            tg.n_sells += 1
            # Exchange is the counterparty (buys)
            ex.realized_pnl -= t.price
            ex.mark_to_market_pnl += t.ground_truth_price - t.price
            ex.net_position += 1
            ex.n_buys += 1

    return groups


# ---------------------------------------------------------------------------
# Simulation result
# ---------------------------------------------------------------------------

@dataclass
class SimResult:
    trades: List[Trade]
    pnl: dict[str, GroupPnL]
    config: SimConfig
    ground_truth_price: float


# ---------------------------------------------------------------------------
# Main simulation loop
# ---------------------------------------------------------------------------

def run_simulation(config: SimConfig) -> SimResult:
    rng = np.random.default_rng(config.random_seed)
    ground_truth_price = float(sigmoid(config.ground_truth_logit))

    exchange = Exchange(config, rng)

    # -- Generate sharps with limit-order CIs --
    sharps: list[Sharp] = []
    for i in range(config.n_sharps):
        ci_lo_logit, ci_hi_logit = generate_ci(
            config.ground_truth_logit,
            config.ci_half_width_mu,
            config.sharp_noise_std,
            rng,
        )
        sharps.append(Sharp(
            id=i,
            ci_lo_price=float(sigmoid(ci_lo_logit)),
            ci_hi_price=float(sigmoid(ci_hi_logit)),
        ))

    n_squares = math.ceil(config.n_sharps / config.sharp_to_square_ratio)

    trades: list[Trade] = []
    timestamp = 0

    # -- Sharp priority pass ------------------------------------------------
    def _sharp_priority_pass() -> None:
        nonlocal timestamp
        while True:
            bid, ask = exchange.get_prices_for_trader()

            triggered: list[tuple[Sharp, str, float]] = []
            for s in sharps:
                if s.filled:
                    continue
                # Buy: exchange ask < sharp's pessimistic lower bound
                if ask < s.ci_lo_price:
                    triggered.append((s, "buy", ask))
                # Sell: exchange bid > sharp's optimistic upper bound
                elif bid > s.ci_hi_price:
                    triggered.append((s, "sell", bid))

            if not triggered:
                break

            # Random tie-break – pick one uniformly
            idx = int(rng.integers(len(triggered)))
            sharp_obj, side, price = triggered[idx]
            sharp_obj.filled = True

            trades.append(Trade(
                timestamp=timestamp,
                trader_type="sharp",
                trader_id=sharp_obj.id,
                side=side,
                price=price,
                ground_truth_price=ground_truth_price,
                exchange_bid=bid,
                exchange_ask=ask,
            ))
            exchange.update_after_trade(side, price)
            timestamp += 1

    # -- Main heartbeat loop ------------------------------------------------
    for sq_idx in range(n_squares):
        # (a) Sharp priority pass before each square arrival
        _sharp_priority_pass()

        # (b) Generate one square trader
        if rng.random() < config.bias_pct:
            ref_logit = config.ground_truth_logit + config.bias_value
        else:
            ref_logit = config.ground_truth_logit

        ci_lo_logit, ci_hi_logit = generate_ci(
            ref_logit, config.ci_half_width_mu, config.square_noise_std, rng,
        )
        sq_ci_lo = float(sigmoid(ci_lo_logit))
        sq_ci_hi = float(sigmoid(ci_hi_logit))

        bid, ask = exchange.get_prices_for_trader()

        side: str | None = None
        price: float = 0.0
        if ask < sq_ci_lo:
            side = "buy"
            price = ask
        elif bid > sq_ci_hi:
            side = "sell"
            price = bid

        if side is not None:
            trades.append(Trade(
                timestamp=timestamp,
                trader_type="square",
                trader_id=sq_idx,
                side=side,
                price=price,
                ground_truth_price=ground_truth_price,
                exchange_bid=bid,
                exchange_ask=ask,
            ))
            exchange.update_after_trade(side, price)
            timestamp += 1

            # Re-check sharps after a square trade moves prices
            _sharp_priority_pass()

    pnl = compute_pnl(trades)
    return SimResult(
        trades=trades,
        pnl=pnl,
        config=config,
        ground_truth_price=ground_truth_price,
    )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run the Market Demand Surge Simulator and print results."
    )
    parser.add_argument("--ground-truth-logit", type=float, default=0.0)
    parser.add_argument("--n-sharps", type=int, default=10)
    parser.add_argument("--sharp-to-square-ratio", type=float, default=0.5)
    parser.add_argument("--ci-half-width-mu", type=float, default=1.0)
    parser.add_argument("--sharp-noise-std", type=float, default=0.3)
    parser.add_argument("--square-noise-std", type=float, default=1.5)
    parser.add_argument("--exchange-method", choices=["A", "B"], default="A")
    parser.add_argument("--method-b-noise-std", type=float, default=0.1)
    parser.add_argument("--bias-value", type=float, default=0.0)
    parser.add_argument("--bias-pct", type=float, default=0.0)
    parser.add_argument("--random-seed", type=int, default=42)
    args = parser.parse_args()

    config = SimConfig(
        ground_truth_logit=args.ground_truth_logit,
        n_sharps=args.n_sharps,
        sharp_to_square_ratio=args.sharp_to_square_ratio,
        ci_half_width_mu=args.ci_half_width_mu,
        sharp_noise_std=args.sharp_noise_std,
        square_noise_std=args.square_noise_std,
        exchange_method=args.exchange_method,
        method_b_noise_std=args.method_b_noise_std,
        bias_value=args.bias_value,
        bias_pct=args.bias_pct,
        random_seed=args.random_seed,
    )

    result = run_simulation(config)

    print(f"\n{'='*60}")
    print(f"  Ground truth price : {result.ground_truth_price:.6f}")
    print(f"  Exchange method    : {config.exchange_method}")
    print(f"  Total trades       : {len(result.trades)}")
    n_squares = math.ceil(config.n_sharps / config.sharp_to_square_ratio)
    n_sharps_filled = sum(1 for t in result.trades if t.trader_type == "sharp")
    n_squares_filled = sum(1 for t in result.trades if t.trader_type == "square")
    print(f"  Sharp fill rate    : {n_sharps_filled}/{config.n_sharps}")
    print(f"  Square fill rate   : {n_squares_filled}/{n_squares}")
    print(f"{'='*60}")

    if result.trades:
        print(f"\n{'Timestamp':<12}{'Type':<10}{'Side':<8}{'Price':>10}  {'Bid':>10}  {'Ask':>10}")
        print("-" * 60)
        for t in result.trades:
            print(
                f"{t.timestamp:<12}{t.trader_type:<10}{t.side:<8}"
                f"{t.price:>10.6f}  {t.exchange_bid:>10.6f}  {t.exchange_ask:>10.6f}"
            )
    else:
        print("\n  No trades executed with these parameters.")
        print("  Try --bias-value 3.0 --bias-pct 1.0 to generate trades.")

    print(f"\n{'Group':<12}{'Realized P&L':>16}{'MTM P&L':>14}{'Net Pos':>10}{'Buys':>8}{'Sells':>8}")
    print("-" * 68)
    for group in ("exchange", "sharps", "squares"):
        p = result.pnl[group]
        print(
            f"{group:<12}{p.realized_pnl:>+16.6f}{p.mark_to_market_pnl:>+14.6f}"
            f"{p.net_position:>10}{p.n_buys:>8}{p.n_sells:>8}"
        )
