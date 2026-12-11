# Tinsel: a routing agent for TabPFN

Door 10 of the Advent of TabPFN-4 calendar. Tinsel takes a question and one CSV. If the question
asks for a value the data does not yet have, Tinsel fits TabPFN and predicts it. If the answer is
already in the data, Tinsel reads it with pandas.

Status: the first prediction run through the TabPFN MCP server is done (2026-12-11, see "Run the
prediction with Claude Code"). The offline path, with the HTW Qwen router and `tabpfn-client`, is
also in place and was checked live earlier.

## Setup

```bash
conda activate door10            # or create it; see requirements.txt
pip install -r requirements.txt
export LOCAL_LLM_BASE_URL=https://f2ki-h100-1.f2.htw-berlin.de:11435/v1  # HTW gateway, needs HTW VPN
export LITELLM_API_KEY=...       # gateway key
export TABPFN_TOKEN=...          # TabPFN client token
```

The model is `qwen3.8-27b` by default. Set `LOCAL_LLM_MODEL` to use another model on the gateway.
Every model call goes through `tinsel/llm.py:complete`, so that is the one place to change.

## Run the prediction with Claude Code

This is the main path. It needs Claude Code, the `door10` environment from Setup, and a Prior Labs
account.

1. Sign in to the TabPFN MCP server once. Start Claude Code in this repo, run `/mcp`, and sign in
   with the Prior Labs account in the browser. The server then lists six tools:
   `prepare_train_set_upload`, `fit`, `get_fit_status`, `prepare_test_set_upload`, `predict` and
   `get_predict_result`.
2. Make the data: `python scripts/make_inventory.py`.
3. Write the three upload files: `python scripts/prepare_tabpfn_files.py`. They go to
   `reports/tinsel/tabpfn_run/`: `x_train.csv` and `y_train.csv` with the 392 rows whose
   `units_sold` is known, and `x_test.csv` with the 24 future rows. The features are `week_start`,
   `toy`, `category`, `unit_price_eur`, `units_planned` and `promo`. The columns that are blank in
   the future rows, `stock_end_of_week` and the target `units_sold`, are not features.
4. Ask Claude Code: `Which toys will run out before the 24th?` The skill in
   `.claude/skills/tinsel/SKILL.md` routes the question to prediction. It uploads the training files
   with the commands the server returns, calls `fit` as regression, polls `get_fit_status`, uploads
   `x_test.csv`, and calls `predict`. Save the returned array of predictions as
   `reports/tinsel/tabpfn_run/predictions.json`, in the row order of `x_test.csv`.
5. Run the run-out arithmetic in code:

   ```bash
   PYTHONPATH=. python scripts/runout_run.py data/workshop_inventory.csv reports/tinsel/tabpfn_run/predictions.json
   ```

   For each toy, the script starts from the latest recorded stock and adds the planned production
   and subtracts the predicted sales, week by week. It prints the projection and the first run-out
   week per toy. `PYTHONPATH=.` lets the script import `tinsel` from the repo root.

Result of the first run (2026-12-11): four of the eight toys run out in the forecast. Jigsaw puzzle
1000 pieces, glitter unicorn and spinning top run out in the week of 14 December. Plush bear runs out
in the week of 21 December, which includes the 24th. The other four stay above zero.

What the server returns: for regression, the predict tool gives the mean only, with no range. The
server did not report row or column limits in any response. This run used 392 fit rows, 24 predict
rows and 6 features, and the server accepted them.

## Generate the example data

The inventory is synthetic: 8 toys, one row per toy per week, 2026-01-05 to 2026-12-28. Weeks up
to 2026-12-07 have actual sales. The last three weeks have planned production and blank sales.
The script is deterministic.

```bash
python scripts/make_inventory.py    # writes data/workshop_inventory.csv
```

## Ask a question

```bash
python -m tinsel --csv data/workshop_inventory.csv "Which toys will run out before the 24th?"
python -m tinsel --csv data/workshop_inventory.csv "How many wooden trains did we make in November?"
```

Output shows the route, the reason for it, the fit report (for prediction), the predictions table,
and the answer.

## How routing works

1. The model gets the column names, types, the first five rows, a short description of each column
   (`data/workshop_inventory.schema.txt`), and the question.
2. It returns JSON with `route` (`prediction` or `lookup`), `reason`, and either:
   - `target`: the column to predict, for `prediction`; or
   - `code`: pandas code that sets `result`, for `lookup`.
3. **Lookup:** the code runs on a copy of the table and its `result` is the answer.
4. **Prediction:** the fit check runs first (see below). If the table fits, TabPFN is fitted on the
   rows with a known target and predicts the rest. It returns the mean and the 10% and 90%
   quantiles. The model then writes a plain-language answer from that table.

### Fit checks before TabPFN runs

- The target column exists.
- There are rows to predict, and at least 2 rows with a known target.
- Training rows and feature columns are within the model's limits, read from the TabPFN server.
- Columns blank on the rows to predict are dropped (e.g. `stock_end_of_week`). They would leak
  nothing, but they cannot be used as features either.
- Task: a numeric target with 11 or more distinct values is regression. Anything else is
  classification, and the class count must be within the model's limit.

If a check fails, Tinsel says why and does not call TabPFN.

## What runs where

Decided by Mario (2026-12-11):

- **Agent host:** a Claude Code project. The skill `.claude/skills/tinsel/SKILL.md` tells Claude
  how to route, check the fit, and answer. On this MCP path, Claude Code does the routing and the answer.
- **Offline router:** HTW Qwen (`python -m tinsel`, `tinsel/llm.py`) stays as the offline router,
  for runs without Claude Code.
- **TabPFN access:** the TabPFN MCP server (`.mcp.json`, `https://api.priorlabs.ai/mcp/server`).
  Log in once with `/mcp` in Claude Code (Prior Labs account, browser).
- **Run-out arithmetic:** `tinsel/runout.py`, plain Python.
- **Data and schema:** `scripts/make_inventory.py`, `data/workshop_inventory.csv` and its
  `.schema.txt`.

The offline Python path, not switched:

- `python -m tinsel` routes through the HTW Qwen gateway (`tinsel/llm.py`) and fits TabPFN with
  `tabpfn-client` (`tinsel/predict.py`, `tinsel/limits.py`). It was used for the runs above.
- The fit-check limits in `tinsel/limits.py` come from the `tabpfn-client` server settings. The MCP
  path will need its own source for those limits.

The MCP path is tested: login done, first run done (see "Run the prediction with Claude Code"). The
server does not report row or column limits, so the fit checks on this path rest on that run, not on
a documented limit.

## Tests

```bash
python -m pytest -q
```

The suite runs offline. It uses a fake model call and fixed limits, and it never calls the model
gateway or the TabPFN API.

## End-to-end run

Router check (live, `qwen3.8-27b`):

- Lookup, "How many wooden trains did we make in November?": route `lookup`, code sums
  `units_planned` for "wooden train" toys in 2026-11. Answer: **128**.
- Prediction, "Which toys will run out before the 24th?": route `prediction`, but the target chosen
  is `stock_end_of_week`, not `units_sold`. The question literally asks about stock, so this is a
  defensible reading, but forecasting stock from production plans is weak. Resolved: target is
  `units_sold` (see "Target choice").

Prediction run (live, `qwen3.8-27b` routing, TabPFN regression on `units_sold`):

- Route: `prediction`, target `units_sold`, 392 training rows, 24 rows to predict, 6 features.
- TabPFN forecasts for the three future weeks, per toy (mean, with the 10% to 90% range), for
  example: spinning top 91 (88 to 94) against a plan of 90; toy drum 24 (17 to 33) against a plan
  of 21.
- The answer text is **wrong**. It says all eight toys run out before the 24th. The explanation
  step had no current stock per toy, so it judged run-out from forecast demand alone. The rocking
  horse, for one, ended December 7 with 87 in stock and sells about 5 a week.
- Change made after this run (decision by Mario): the explanation step now also gets the latest
  recorded stock per toy (`stock_end_of_week` at the last recorded week), so it compares the forecast
  with the stock on hand. A test checks that the explanation input changes when the stock changes.
  The explanation still does the comparison itself; nothing is projected in code.
- Rerun with the stock context: route and fit as before. (Superseded: see the projection rerun below.) Answer: "The jigsaw
  puzzle, glitter unicorn and spinning top are already out of stock. The toy drum is expected to run
  out before the 24th, since its stock of 9 is below the predicted ~24 sales for 14 December." Checked by
  hand against the data: the three at zero stock are correct as to stock, but the answer ignores the
  planned production for those weeks. The drum claim is wrong: 9 + 21 planned - 24 forecast is still
  positive. The plush bear is missed: 6 + 54 planned - 57 forecast is negative by late December. The
  answer is therefore partly wrong. The model does the arithmetic, which is the weakness.
- The first upload attempts failed with a DNS error and were retried by the client; the run then
  completed.

## Target choice for "will run out" questions

The router is asked to predict `units_sold` (demand), not `stock_end_of_week`. Reasons:

- `stock_end_of_week` is derived from production and sales, and it is blank on the rows to predict.
  Forecasting it from production plans alone is weak: the stock figure depends on the sales it is
  supposed to forecast.
- A run-out question is a comparison: forecast demand, then set it against the latest recorded stock
  and the planned production. TabPFN forecasts the demand; `tinsel/runout.py` does the comparison in
  code.

The rule is stated in `data/workshop_inventory.schema.txt`, which the router reads. The decision
is Mario's (2026-12-11).

Projection, in code (`tinsel/runout.py`): for each toy and forecast week, stock = previous stock +
planned production - forecast sales, starting from the latest recorded stock. The first week with a
negative end-of-week stock is the run-out week. The explanation step gets this table, the latest
stock, and the 24 most recent recorded rows, and writes the answer from them.

## Known limits

- The lookup code is written by the LLM and runs with `exec`. Use it on tables you trust.
- Routing is one model call with no retry. A reply that is not the expected JSON raises an error.
- The router's choice of prediction target is checked only by the schema rule above, not by code.
- The projection ignores lost sales and timing within a week. "Before the 24th" is answered by week,
  and the 24th falls inside the week starting 21 December.
- Feature importance is not included.

### Rerun with the run-out projection in code

Same question and token route as above; output in `scratch/run_prediction_projection.txt`.

- Answer: "The jigsaw puzzle 1000 pieces, glitter unicorn, and spinning top will run out before the
  24th, as their projected stock drops below zero starting in the week of December 14th. The plush
  bear is also projected to run out during the week of December 21st, which includes the 24th."
- Checked by hand against the CSV and the forecast means: jigsaw -0.5, glitter -0.3 and spinning top
  -0.9 in the week of 14 December; plush bear 2.9, then -1.6 in the week of 21 December; toy drum stays
  positive (2.3 at the end of 28 December), so it is correctly left out.
