import marimo

__generated_with = "0.21.0"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import math
    import engine

    return engine, go, make_subplots, math, mo


@app.cell
def _(mo):
    mo.md("""
    # Market Demand Surge Simulator

    Interactive exploration of a market with **sharps** (informed limit-order traders)
    and **squares** (less informed traders) trading against an **exchange**.

    Adjust parameters below, then manually run the simulation cell.
    Set runtime to **lazy** so parameter changes don't auto-trigger the simulation.
    """)
    return


@app.cell
def _(mo):
    ground_truth_logit = mo.ui.slider(
        start=-3.0, stop=3.0, step=0.1, value=0.0,
        label="Ground Truth Logit", show_value=True,
    )
    n_sharps = mo.ui.slider(
        start=1, stop=50, step=1, value=10,
        label="Number of Sharps", show_value=True,
    )
    sharp_to_square_ratio = mo.ui.number(
        start=0.01, stop=1.0, step=0.01, value=0.5,
        label="Sharp-to-Square Ratio",
    )
    ci_half_width_mu = mo.ui.slider(
        start=0.1, stop=3.0, step=0.1, value=1.0,
        label="CI Half-Width \u03bc", show_value=True,
    )
    sharp_noise_std = mo.ui.slider(
        start=0.01, stop=2.0, step=0.01, value=0.3,
        label="Sharp Noise \u03c3", show_value=True,
    )
    square_noise_std = mo.ui.slider(
        start=0.1, stop=3.0, step=0.1, value=1.5,
        label="Square Noise \u03c3", show_value=True,
    )
    method_b_noise_std = mo.ui.slider(
        start=0.01, stop=1.0, step=0.01, value=0.1,
        label="Method B Noise \u03c3", show_value=True,
    )
    bias_value = mo.ui.slider(
        start=-2.0, stop=2.0, step=0.1, value=0.0,
        label="Bias Value", show_value=True,
    )
    bias_pct = mo.ui.slider(
        start=0.0, stop=1.0, step=0.05, value=0.0,
        label="Bias %", show_value=True,
    )
    random_seed = mo.ui.number(
        start=0, stop=99999, step=1, value=42,
        label="Random Seed",
    )

    mo.hstack(
        [
            mo.vstack([
                mo.md("**Market**"),
                ground_truth_logit,
                n_sharps,
                sharp_to_square_ratio,
                ci_half_width_mu,
            ]),
            mo.vstack([
                mo.md("**Noise**"),
                sharp_noise_std,
                square_noise_std,
                method_b_noise_std,
            ]),
            mo.vstack([
                mo.md("**Bias**"),
                bias_value,
                bias_pct,
            ]),
            mo.vstack([
                mo.md("**Seed**"),
                random_seed,
            ]),
        ],
        widths="equal",
    )
    return (
        bias_pct,
        bias_value,
        ci_half_width_mu,
        ground_truth_logit,
        method_b_noise_std,
        n_sharps,
        random_seed,
        sharp_noise_std,
        sharp_to_square_ratio,
        square_noise_std,
    )


@app.cell
def _(
    bias_pct,
    bias_value,
    ci_half_width_mu,
    engine,
    ground_truth_logit,
    method_b_noise_std,
    mo,
    n_sharps,
    random_seed,
    sharp_noise_std,
    sharp_to_square_ratio,
    square_noise_std,
):
    _shared = dict(
        ground_truth_logit=ground_truth_logit.value,
        n_sharps=int(n_sharps.value),
        sharp_to_square_ratio=sharp_to_square_ratio.value,
        ci_half_width_mu=ci_half_width_mu.value,
        sharp_noise_std=sharp_noise_std.value,
        square_noise_std=square_noise_std.value,
        method_b_noise_std=method_b_noise_std.value,
        bias_value=bias_value.value,
        bias_pct=bias_pct.value,
        random_seed=int(random_seed.value),
    )

    result_a = engine.run_simulation(
        engine.SimConfig(**_shared, exchange_method="A")
    )
    result_b = engine.run_simulation(
        engine.SimConfig(**_shared, exchange_method="B")
    )

    mo.md(
        f"**Simulation complete** \u2014 "
        f"Method A: {len(result_a.trades)} trades | "
        f"Method B: {len(result_b.trades)} trades | "
        f"Ground truth: {result_a.ground_truth_price:.4f}"
    )
    return result_a, result_b


@app.cell
def _(go):
    SHARP_COLOR = "#1f77b4"
    SQUARE_COLOR = "#ff7f0e"
    EXCHANGE_COLOR = "#7f7f7f"
    GT_COLOR = "#d62728"

    TRADE_COMBOS = [
        ("sharp", "buy", SHARP_COLOR, "triangle-up"),
        ("sharp", "sell", SHARP_COLOR, "triangle-down"),
        ("square", "buy", SQUARE_COLOR, "triangle-up"),
        ("square", "sell", SQUARE_COLOR, "triangle-down"),
    ]

    def add_price_traces(fig, trades, gt_price, row=None, col=None, show_legend=True):
        """Add bid/ask envelope, ground-truth line, and trade markers to a figure."""
        _rc = dict(row=row, col=col) if row is not None else {}
        if not trades:
            return

        _ts = [t.timestamp for t in trades]

        fig.add_trace(
            go.Scatter(
                x=_ts,
                y=[t.exchange_ask for t in trades],
                mode="lines",
                name="Ask",
                line=dict(color="rgba(150,150,150,0.5)", dash="dot"),
                showlegend=show_legend,
                legendgroup="envelope",
            ),
            **_rc,
        )

        _bid_fill = (
            {}
            if row is not None
            else dict(fill="tonexty", fillcolor="rgba(200,200,200,0.15)")
        )
        fig.add_trace(
            go.Scatter(
                x=_ts,
                y=[t.exchange_bid for t in trades],
                mode="lines",
                name="Bid",
                line=dict(color="rgba(150,150,150,0.5)", dash="dot"),
                showlegend=show_legend,
                legendgroup="envelope",
                **_bid_fill,
            ),
            **_rc,
        )

        _hline_kw = dict(y=gt_price, line_dash="dash", line_color=GT_COLOR)
        if show_legend:
            _hline_kw["annotation_text"] = f"GT: {gt_price:.4f}"
        fig.add_hline(**_hline_kw, **_rc)

        for _ttype, _side, _color, _symbol in TRADE_COMBOS:
            _sub = [
                t for t in trades if t.trader_type == _ttype and t.side == _side
            ]
            if _sub:
                fig.add_trace(
                    go.Scatter(
                        x=[t.timestamp for t in _sub],
                        y=[t.price for t in _sub],
                        mode="markers",
                        name=f"{_ttype} {_side}",
                        marker=dict(color=_color, symbol=_symbol, size=9),
                        showlegend=show_legend,
                        legendgroup=f"{_ttype}_{_side}",
                        hovertemplate=(
                            f"t=%{{x}}<br>price=%{{y:.4f}}<br>"
                            f"{_ttype} {_side}<extra></extra>"
                        ),
                    ),
                    **_rc,
                )

    return SHARP_COLOR, SQUARE_COLOR, add_price_traces


@app.cell
def _(add_price_traces, go, result_a):
    _fig = go.Figure()
    if result_a.trades:
        add_price_traces(_fig, result_a.trades, result_a.ground_truth_price)
    else:
        _fig.add_annotation(
            text="No trades executed",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=20),
        )
    _fig.update_layout(
        title="Price Time-Series (Method A)",
        xaxis_title="Timestamp",
        yaxis_title="Price",
        hovermode="closest",
        template="plotly_white",
        height=500,
    )
    price_tab = _fig
    return (price_tab,)


@app.cell
def _(go, mo, result_a):
    _pnl = result_a.pnl
    _groups = ["exchange", "sharps", "squares"]

    _fig = go.Figure()
    _fig.add_trace(
        go.Bar(
            x=_groups,
            y=[_pnl[g].realized_pnl for g in _groups],
            name="Realized P&L",
            marker_color="#636EFA",
        )
    )
    _fig.add_trace(
        go.Bar(
            x=_groups,
            y=[_pnl[g].mark_to_market_pnl for g in _groups],
            name="Mark-to-Market P&L",
            marker_color="#EF553B",
        )
    )
    _fig.update_layout(
        title="P&L Breakdown (Method A)",
        barmode="group",
        yaxis_title="P&L",
        template="plotly_white",
        height=400,
    )

    _rows = "\n".join(
        f"| {g} | {_pnl[g].realized_pnl:+.4f} | "
        f"{_pnl[g].mark_to_market_pnl:+.4f} | "
        f"{_pnl[g].net_position} | {_pnl[g].n_buys} | {_pnl[g].n_sells} |"
        for g in _groups
    )
    _table = mo.md(
        "| Group | Realized P&L | MTM P&L | Net Position | Buys | Sells |\n"
        "|-------|-------------|---------|-------------|------|-------|\n"
        + _rows
    )

    pnl_tab = mo.vstack([_fig, _table])
    return (pnl_tab,)


@app.cell
def _(add_price_traces, go, make_subplots, mo, result_a, result_b):
    _fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Method A", "Method B"),
        shared_yaxes=True,
        horizontal_spacing=0.05,
    )
    add_price_traces(
        _fig, result_a.trades, result_a.ground_truth_price, row=1, col=1
    )
    add_price_traces(
        _fig,
        result_b.trades,
        result_b.ground_truth_price,
        row=1,
        col=2,
        show_legend=False,
    )
    _fig.update_layout(
        title="Price Comparison \u2014 Method A vs B",
        hovermode="closest",
        template="plotly_white",
        height=450,
    )
    _fig.update_xaxes(title_text="Timestamp")
    _fig.update_yaxes(title_text="Price", row=1, col=1)

    _groups = ["exchange", "sharps", "squares"]
    _pnl_fig = go.Figure()
    _pnl_fig.add_trace(
        go.Bar(
            x=_groups,
            y=[result_a.pnl[g].mark_to_market_pnl for g in _groups],
            name="Method A",
            marker_color="rgba(31, 119, 180, 0.8)",
        )
    )
    _pnl_fig.add_trace(
        go.Bar(
            x=_groups,
            y=[result_b.pnl[g].mark_to_market_pnl for g in _groups],
            name="Method B",
            marker_color="rgba(255, 127, 14, 0.8)",
        )
    )
    _pnl_fig.update_layout(
        title="Mark-to-Market P&L Comparison",
        barmode="group",
        yaxis_title="MTM P&L",
        template="plotly_white",
        height=350,
    )

    _rows = "\n".join(
        f"| {g} | {result_a.pnl[g].mark_to_market_pnl:+.4f} | "
        f"{result_b.pnl[g].mark_to_market_pnl:+.4f} | "
        f"{result_b.pnl[g].mark_to_market_pnl - result_a.pnl[g].mark_to_market_pnl:+.4f} |"
        for g in _groups
    )
    _summary = mo.md(
        "| Group | Method A MTM | Method B MTM | Difference (B\u2212A) |\n"
        "|-------|-------------|-------------|------------------|\n"
        + _rows
    )

    compare_tab = mo.vstack([_fig, _pnl_fig, _summary])
    return (compare_tab,)


@app.cell
def _(SHARP_COLOR, SQUARE_COLOR, go, math, mo, result_a, result_b):
    def _count(trades):
        _c = {"sharp_buy": 0, "sharp_sell": 0, "square_buy": 0, "square_sell": 0}
        for _t in trades:
            _c[f"{_t.trader_type}_{_t.side}"] += 1
        return _c

    _ca = _count(result_a.trades)
    _cb = _count(result_b.trades)
    _methods = ["Method A", "Method B"]

    _fig = go.Figure()
    for _key, _name, _color, _opacity in [
        ("sharp_buy", "Sharp Buys", SHARP_COLOR, 0.9),
        ("sharp_sell", "Sharp Sells", SHARP_COLOR, 0.5),
        ("square_buy", "Square Buys", SQUARE_COLOR, 0.9),
        ("square_sell", "Square Sells", SQUARE_COLOR, 0.5),
    ]:
        _fig.add_trace(
            go.Bar(
                x=_methods,
                y=[_ca[_key], _cb[_key]],
                name=_name,
                marker_color=_color,
                opacity=_opacity,
            )
        )
    _fig.update_layout(
        title="Trade Distribution by Type and Side",
        barmode="stack",
        yaxis_title="Number of Trades",
        template="plotly_white",
        height=400,
    )

    _ns = result_a.config.n_sharps
    _nsq = math.ceil(_ns / result_a.config.sharp_to_square_ratio)
    _sf_a = sum(1 for _t in result_a.trades if _t.trader_type == "sharp")
    _sf_b = sum(1 for _t in result_b.trades if _t.trader_type == "sharp")
    _sq_a = sum(1 for _t in result_a.trades if _t.trader_type == "square")
    _sq_b = sum(1 for _t in result_b.trades if _t.trader_type == "square")

    _stats = mo.md(
        f"| Metric | Method A | Method B |\n"
        f"|--------|----------|----------|\n"
        f"| Total trades | {len(result_a.trades)} | {len(result_b.trades)} |\n"
        f"| Sharp fill rate | {_sf_a}/{_ns} "
        f"({100 * _sf_a / max(_ns, 1):.0f}%) | {_sf_b}/{_ns} "
        f"({100 * _sf_b / max(_ns, 1):.0f}%) |\n"
        f"| Square participation | {_sq_a}/{_nsq} "
        f"({100 * _sq_a / max(_nsq, 1):.0f}%) | {_sq_b}/{_nsq} "
        f"({100 * _sq_b / max(_nsq, 1):.0f}%) |"
    )

    _trade_dicts = [
        {
            "timestamp": _t.timestamp,
            "type": _t.trader_type,
            "id": _t.trader_id,
            "side": _t.side,
            "price": round(_t.price, 6),
            "ground_truth": round(_t.ground_truth_price, 6),
            "bid": round(_t.exchange_bid, 6),
            "ask": round(_t.exchange_ask, 6),
        }
        for _t in result_a.trades
    ]

    _table = (
        mo.ui.table(_trade_dicts)
        if _trade_dicts
        else mo.md("*No trades to display*")
    )

    trade_tab = mo.vstack([
        _fig,
        _stats,
        mo.md("### Trade Log (Method A)"),
        _table,
    ])
    return (trade_tab,)


@app.cell
def _(compare_tab, mo, pnl_tab, price_tab, trade_tab):
    mo.ui.tabs(
        {
            "Price Time-Series": price_tab,
            "P&L Breakdown": pnl_tab,
            "A vs B Comparison": compare_tab,
            "Trade Distribution": trade_tab,
        }
    )
    return


if __name__ == "__main__":
    app.run()
