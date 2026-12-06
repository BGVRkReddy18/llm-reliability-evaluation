| # | Model | Pass rate | 95% CI | Passed | Flaky | Avg latency | Tokens |
|---|---|---|---|---|---|---|---|
| 1 | `ollama/llama3.2` | **95.6%** | 91.9%–97.7% | 196/205 | 2 | 838 ms | 29,931 |
| 2 | `ollama/phi3:mini` | **79.0%** | 72.9%–84.0% | 162/205 | 7 | 2,748 ms | 34,915 |

| Category | `ollama/llama3.2` | `ollama/phi3:mini` |
|---|---|---|
| abstention | 100.0% | 100.0% |
| extraction | 100.0% | 84.0% |
| grounded_qa | 100.0% | 96.0% |
| instruction_following | 100.0% | 95.0% |
| reasoning | 70.0% | 80.0% |
| structured_output | 100.0% | 3.3% |

`ollama/llama3.2` vs `ollama/phi3:mini`: 95.6% vs 79.0%, p = 0.0000, **ollama/llama3.2** is significantly better.
