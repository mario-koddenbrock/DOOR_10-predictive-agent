# Advent of TabPFN-4, Door 10: Best Predictive Agent

Open. Entries close 31 Dec 2026, 23:59 CET. Prize: €500 gift card.
Up to 3 entries per person; editable until the door closes.
If you run out of API limits, request an increase and mention ADVENT26.

## Story

The workshop has a new helper, a chatty LLM assistant called Tinsel. Tinsel answers questions about
the toy inventory well, but when someone asks "which toys will run out before the 24th?", Tinsel
makes something up. The elves need Tinsel to know when a question is a prediction and to hand it
to TabPFN.

## The challenge

Build a predictive agent: an LLM agent that takes a question plus a tabular dataset, decides whether
the question is a prediction task, and if it is, hands the work to TabPFN and returns the answer.

Example, with a CSV of workshop inventory and past demand:

- "Which toys will run out before the 24th?" → prediction, call TabPFN
- "How many wooden trains did we make in November?" → lookup, answer from the data

Any framework, any LLM, any dataset. The agent only needs to handle one dataset at a time.

Hints from the brief: decision models such as Jev can help classify a query as lookup vs.
prediction; a coding agent can make that decision too. Lesson 5 of the DeepLearning.AI TabPFN course
is a good starting point.

## What to submit (the simplest version that counts)

- An agent that accepts a question plus a tabular file.
- A routing step that decides "prediction" or "not prediction" (an LLM prompt is fine).
- For prediction questions: pick the target column, run TabPFN, return the result.
- A short video (about 3 minutes) showing one prediction question and one non-prediction question.

## Standout submissions

- An agent that solves a real-life use case or integrates into a UX.
- It handles ambiguous questions and explains its routing choice.
- It checks that the data fits TabPFN (row and column limits, classification vs. regression) before running.
- It returns more than a number: uncertainty, which features mattered, a plain-language explanation.
- Clean integration via the TabPFN MCP server, a tool call, or a skill rather than hand-rolled glue.
- It runs end to end on a real dataset.

## What the judges look for

- Does the routing work, and does the TabPFN call do the right thing.
- A creative use case that shows what a predictive agent is for, not just the mechanics.
- An explainer video (ideally): what was built and why, like showing a friend.
- Clarity and reproducibility: can another elf run it.
- How far past the minimum it went.

## Submission format

- GitHub repo, public, with a README that explains how to run it.
- One paragraph: what the agent does, and how it decides when to call TabPFN.
- YouTube link, about 3 minutes.

## Resources

- DeepLearning.AI course, Lesson 5
- TabPFN repo and docs
- TabPFN MCP server
- Jev decision models
