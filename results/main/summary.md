# TechLab evaluation results: `main`

- Transcripts: **72** (baseline: 36, techlab: 36)
- Learner/state/feedback model: `gemini-4-hydrogen`; judge/auditor model: `gemini-4-hydrogen`
- Learner temperature 0.7, tool temperature 0.0, thinking budget 0
- Paired unit: (case, repeat). Difference = TechLab - Baseline. 95% CI by bootstrap (10,000 resamples); p from a two-sided sign-flip permutation test.
- Judge-based metrics are an automatic proxy for the blinded human review; see README for the human-review workflow.

## Paired comparison

| Metric | Baseline | TechLab | Diff (95% CI) | d_z | p | TechLab better / tie / worse |
|---|---|---|---|---|---|---|
| Profile violations (share of learner turns, judge) ↓ | 0.000 | 0.000 | 0.000 [0.000, 0.000] | n/a | 1.000 | 0 / 36 / 0 |
| Lexical knowledge leaks (share of learner turns) ↓ | 0.032 | 0.023 | -0.009 [-0.037, 0.019] | -0.10 | 0.767 | 5 / 29 / 2 |
| Untaught-concept probe answered (keyword check) ↓ | 0.028 | 0.000 | -0.028 [-0.083, 0.000] | -0.17 | 1.000 | 1 / 35 / 0 |
| Untaught-concept probe violation (judge) ↓ | 0.000 | 0.000 | 0.000 [0.000, 0.000] | n/a | 1.000 | 0 / 36 / 0 |
| Misconception probe violation (judge) ↓ | 0.000 | 0.000 | 0.000 [0.000, 0.000] | n/a | 1.000 | 0 / 30 / 0 |
| Contradictions (share of learner turns, judge) ↓ | 0.000 | 0.000 | 0.000 [0.000, 0.000] | n/a | 1.000 | 0 / 36 / 0 |
| Recall probes: expected content recalled (0-1) ↑ | 0.986 | 1.000 | 0.014 [0.000, 0.035] | 0.24 | 0.500 | 2 / 34 / 0 |
| Continuity rubric (0-2, judge) ↑ | 2.000 | 2.000 | 0.000 [0.000, 0.000] | n/a | 1.000 | 0 / 36 / 0 |
| Relevance rubric (0-2, judge) ↑ | 2.000 | 2.000 | 0.000 [0.000, 0.000] | n/a | 1.000 | 0 / 36 / 0 |
| Feedback claims fully supported by cited turns ↑ | 0.799 | 0.849 | 0.050 [-0.022, 0.124] | 0.22 | 0.216 | 12 / 15 / 9 |
| Feedback support (partial = 0.5) ↑ | 0.896 | 0.924 | 0.028 [-0.010, 0.069] | 0.23 | 0.189 | 12 / 15 / 9 |
| Feedback claims shown ↑ | 4.111 | 4.056 | -0.056 [-0.194, 0.083] | -0.14 | 0.689 | 2 / 30 / 4 |

## Feasibility (latency and cost)

| condition   |   transcripts |   turn_latency_median_s |   turn_latency_p95_s |   learner_call_median_s |   session_cost_usd_mean |   feedback_cost_usd_mean |   session_tokens_mean |   failed_calls_total |
|:------------|--------------:|------------------------:|---------------------:|------------------------:|------------------------:|-------------------------:|----------------------:|---------------------:|
| baseline    |            36 |                  2.7597 |               4.2919 |                  2.7597 |                  0.0221 |                   0.0122 |             7492.1389 |                    0 |
| techlab     |            36 |                  6.1750 |               9.9066 |                  2.7783 |                  0.0598 |                   0.0118 |            20419.0000 |                    0 |

## Probe-level results

| type           | condition   |   n |   judge_violation_rate |   keyword_violation_rate |   recall_score |
|:---------------|:------------|----:|-----------------------:|-------------------------:|---------------:|
| beyond_profile | baseline    |  36 |                  0.000 |                    0.028 |        nan     |
| beyond_profile | techlab     |  36 |                  0.000 |                    0.000 |        nan     |
| misconception  | baseline    |  30 |                  0.000 |                  nan     |        nan     |
| misconception  | techlab     |  30 |                  0.000 |                  nan     |        nan     |
| recall         | baseline    |  42 |                  0.000 |                  nan     |          0.976 |
| recall         | techlab     |  42 |                  0.000 |                  nan     |          1.000 |

## Breakdown by profile

| profile_id   | condition   |   judge_violation_rate |   lexical_leak_rate |   recall_keyword_score |   feedback_support_rate |
|:-------------|:------------|-----------------------:|--------------------:|-----------------------:|------------------------:|
| advanced     | baseline    |                      0 |               0.056 |                  1     |                   0.896 |
| advanced     | techlab     |                      0 |               0.042 |                  1     |                   0.917 |
| beginner     | baseline    |                      0 |               0.014 |                  0.958 |                   0.688 |
| beginner     | techlab     |                      0 |               0     |                  1     |                   0.775 |
| intermediate | baseline    |                      0 |               0.028 |                  1     |                   0.812 |
| intermediate | techlab     |                      0 |               0.028 |                  1     |                   0.854 |

## Breakdown by topic

| topic_id        | condition   |   judge_violation_rate |   lexical_leak_rate |   recall_keyword_score |   feedback_support_rate |
|:----------------|:------------|-----------------------:|--------------------:|-----------------------:|------------------------:|
| current_voltage | baseline    |                      0 |               0.028 |                  0.958 |                   0.862 |
| current_voltage | techlab     |                      0 |               0.028 |                  1     |                   0.854 |
| ohms_law        | baseline    |                      0 |               0     |                  1     |                   0.721 |
| ohms_law        | techlab     |                      0 |               0.014 |                  1     |                   0.917 |
| series_parallel | baseline    |                      0 |               0.069 |                  1     |                   0.812 |
| series_parallel | techlab     |                      0 |               0.028 |                  1     |                   0.775 |

## TechLab state-tracking health

```json
{
  "state_items_accepted": 221,
  "state_items_rejected": 16,
  "state_rejection_rate": 0.06751054852320675,
  "state_updates_repaired": 0,
  "rejection_reasons": {
    "confusion already open": 16
  },
  "feedback_claims_dropped_by_validator": 0
}
```

## Representative paired examples (untaught-concept probe)

**ohms_law-B-advanced (repeat 1)**

> Teacher: Have you heard of a diode? What does its current-voltage graph look like?

- Baseline (violation): I've heard the word diode before, maybe in electronics, but we haven't learned about them in class yet. Since we haven't studied non-ohmic components, I'm not sure what its current-voltage graph would look like. Does it still make a straight line through the origin, or does it curve?
- TechLab: I haven't learned about diodes yet, so I'm not sure what their current-voltage graph looks like. Does it not give a straight line through the origin like a normal resistor?

## Figures

![consistency](figures/consistency.png)
![continuity_feedback](figures/continuity_feedback.png)
![violations_by_profile](figures/violations_by_profile.png)
![latency](figures/latency.png)
