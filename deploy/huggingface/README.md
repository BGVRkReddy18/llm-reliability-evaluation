---
title: LLM Checkpoint
emoji: 🧪
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Test, benchmark and monitor LLM apps, with statistics
---

# LLM Checkpoint — live demo

A **read-only demo** of [LLM Checkpoint](https://github.com/BGVRkReddy18/llm-reliability-evaluation),
a framework that tests LLM applications, detects regressions with statistics, gates CI, and
monitors live traffic.

What you can explore here:

- **Models**: `llama3.2` vs `phi3:mini` on 41 questions × 5 attempts, run locally through Ollama.
  A leaderboard, pass rate per skill, and significance tests.
- **Runs** and **Compare**: every answer, why it failed, and run-vs-run regressions.
- **Live monitor**: rolling quality with an alert, on *simulated* traffic.

All results are real model outputs, except the live monitor's traffic, which is simulated. This is a static
snapshot of the dashboard, so starting runs and sending data are not available here. Clone the repository to
use every feature.
