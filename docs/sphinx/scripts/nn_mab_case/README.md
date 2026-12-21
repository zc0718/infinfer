# Neural contextual bandit showcase

`nn-mab.cxx` (under `docs/doxygen/dox/demos/`) runs a 6→6→3 graph in
`INFR_GRAPH_STEP` mode over three simplified Treasury arms:

- cash: the 3-month bill carry,
- 2-year: carry minus a 1.9-year duration effect from the 2-year yield change,
- 10-year: carry minus a 7.5-year duration effect from the 10-year yield change.

The six inputs are normalised yield-curve features (10Y−3M slope, 10Y−2Y slope,
1-day and 5-day 10Y changes, 1-day 2Y change, and 20-day 10Y volatility). Each
day the graph predicts next-day rewards, the caller adds the UCB exploration
bonus, chooses an arm, writes the realised reward into the chosen arm's target
slot, runs `infr_graph_backward`, and calls `infr_graph_step`.

## Data

The input is the public **U.S. Department of the Treasury, Daily Treasury Par
Yield Curve Rates** CSV for 2019–2024, published by the U.S. government
(public-domain data), fetched from the official `home.treasury.gov` endpoint by
`run_case.py` and cached under the gitignored `workspace/datasets/nn_mab/`
directory. Values are stored in percent and converted to decimal in the demo.

The arms are **duration-approximated total-return proxies**, not executable
trades: there are no transaction costs, financing spreads, taxes, or slippage,
and the 2-year/10-year legs are approximated with fixed durations. The page
reports these boundaries explicitly.

## Reproduce

```sh
python3 docs/sphinx/scripts/nn_mab_case/run_case.py --refresh --check
```

The command downloads the official CSV cache if needed, builds the library and
demo with the same plain-compiler path as the other documentation examples,
runs the demo, prints `mab_summary.txt`, and verifies that a second run produces
byte-identical `mab_matrix.csv` and `mab_trace.csv`.
