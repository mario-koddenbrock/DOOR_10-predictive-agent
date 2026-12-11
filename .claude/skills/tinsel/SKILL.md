---
name: tinsel
description: Answer one question about one CSV table. Use when the user asks a question about a table in data/ or a CSV they name. Routes the question to lookup (answer from the data with pandas) or prediction (fit and predict with TabPFN through the TabPFN MCP server). Use for "which will...", "how many will...", "will X happen", forecasts, and for plain counts or totals from the data.
---

# Tinsel: lookup or TabPFN prediction

You are the analyst. TabPFN is the model. Answer from the data when the answer is already there.
Hand the prediction to TabPFN when it is not.

## 1. Read the table

- Open the CSV's columns and the first rows.
- If `<csv stem>.schema.txt` exists next to the CSV, read it. It describes the columns and the
  forecasting rules.
- Stage working files in `reports/tinsel/`, gitignored. Do not write to /tmp.

## 2. Route the question

Say the route and the reason in one line.

- **lookup**: the answer is recorded in the rows. Write a short pandas snippet that sets `result`,
  run it with `python -c` or a file under `reports/tinsel/`, and report the value with the code.
- **prediction**: the answer is not in the rows, such as a future week or an outcome not yet
  recorded. Continue to step 3.

Dates are ISO text (YYYY-MM-DD). Match names case-insensitively.

## 3. Prediction: check the fit, then call TabPFN

- Target: the column to predict. For "will run out" questions the target is `units_sold`
  (demand), not stock. The schema file says why.
- Fit rows: rows where the target is filled. Predict rows: rows where it is blank.
- Check before upload: at least 2 fit rows, at least 1 predict row, features are not blank on the
  predict rows (drop those columns and say so), and the table is within the TabPFN MCP server's
  limits. The MCP server has not reported its limits in any response so far; do not assume numbers,
  and say so if a limit is the reason a table is refused.
- Classification vs regression: a numeric target with 11 or more distinct values is regression;
  anything else is classification.
- Call the TabPFN MCP tools to fit on the fit rows and predict the predict rows. For regression the
  predict tool returns the mean only, with no range: report the mean and say that no range is
  available. For classification it returns class probabilities.

## 4. Run-out questions: arithmetic in code

Do not estimate the run-out in your head. Compute it with pandas, per toy and week:

    stock_end = stock_start + planned - forecast_sales

starting from the latest recorded stock. The first week with stock_end below zero is the run-out week.
`tinsel/runout.py` has the same arithmetic in Python: `project_runout` and `runout_summary`.

## 5. Answer

Give the answer in plain language first, with the numbers behind it: the forecast, the range, and the
projected stock. Say what you dropped and why. Say which week a run-out falls in, and whether that
week includes the date the user asked about.

Do not give a result you have not computed.
