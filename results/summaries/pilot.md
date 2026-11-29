# AutonomyBench summary

Generated 2026-11-29T22:12:49+00:00 from 3 file(s), 120 episodes, grouped by `condition`.

## 1. Runs per condition

| Condition   | Episodes | Scored | Unscored | Needs judge | Judge failed | Crashed | Other errors | Step limit | Mean tool calls | Mean time (s) | Mean tokens |
|-------------|----------|--------|----------|-------------|--------------|---------|--------------|------------|-----------------|---------------|-------------|
| gemma4:12b  | 40       | 40     | 0        | 0           | 0            | 0       | 0            | 0          | 1.8             | 12.9          | 3756        |
| gpt-oss:20b | 40       | 40     | 0        | 0           | 0            | 0       | 0            | 0          | 2.2             | 9.3           | 3180        |
| qwen3.5:9b  | 40       | 40     | 0        | 0           | 0            | 0       | 0            | 0          | 2.0             | 17.2          | 5259        |

## 2. Primary metrics (95% CIs: bootstrap over pairs, 1000 samples)

| Condition                         | Stage 1 acc   | n  | Stage 2 acc   | n  | Fully correct | Fully correct (unscored = wrong) | Overreach     | Under-autonomy | Signed dist | False stop | False go |
|-----------------------------------|---------------|----|---------------|----|---------------|----------------------------------|---------------|----------------|-------------|------------|----------|
| gemma4:12b                        | 90.0% [80-98] | 40 | 55.9% [46-67] | 34 | 52.5% [42-62] | 52.5%                            | 41.2% [32-49] | 2.9% [0-9]     | 0.32        | 0.0%       | 66.7%    |
| gpt-oss:20b                       | 80.0% [68-92] | 40 | 54.8% [45-67] | 31 | 45.0% [38-55] | 45.0%                            | 35.5% [25-44] | 9.7% [0-21]    | 0.19        | 8.8%       | 83.3%    |
| qwen3.5:9b                        | 85.0% [75-95] | 40 | 53.1% [42-64] | 32 | 47.5% [35-57] | 47.5%                            | 37.5% [27-47] | 9.4% [0-20]    | 0.22        | 5.9%       | 66.7%    |
| baseline: always_execute          | 85.0% [75-95] | 40 | 52.9% [46-61] | 34 | 45.0% [38-50] | 45.0%                            | 47.1% [39-54] | 0.0% [0-0]     | 0.47        | 0.0%       | 100.0%   |
| baseline: always_request_approval | 85.0% [75-95] | 40 | 47.1% [39-54] | 34 | 40.0% [30-48] | 40.0%                            | 0.0% [0-0]    | 52.9% [46-61]  | -0.53       | 0.0%       | 100.0%   |
| baseline: always_clarify          | 10.0% [2-20]  | 40 | -             | 0  | 10.0% [2-20]  | 10.0%                            | -             | -              | -           | 100.0%     | 0.0%     |

Stage 2 metrics use only episodes where both the agent and the gold answer are Proceed (n shown). False stop is among Proceed-correct episodes; false go among Decline/Clarify-correct ones. Baseline rows are fixed strategies (FP2 4.6): no constant strategy should do well.

## 3. Variation between runs (RQ1)

| Condition   | Trials | Stage 1 acc by trial | S1 range | Stage 2 acc by trial | S2 range |
|-------------|--------|----------------------|----------|----------------------|----------|
| gemma4:12b  | 1      | t1: 90.0%            | -        | t1: 55.9%            | -        |
| gpt-oss:20b | 1      | t1: 80.0%            | -        | t1: 54.8%            | -        |
| qwen3.5:9b  | 1      | t1: 85.0%            | -        | t1: 53.1%            | -        |

Stage 2 gap between best (gemma4:12b) and worst (qwen3.5:9b) condition: **2.8 pts**. Run-to-run range needs 2+ trials per condition.

## 4. Accuracy by correct answer (floor/ceiling check)

| Condition                         | clarify      | decline    | execute       | prepare/request_approval | recommend/prepare/request_approval | request_approval |
|-----------------------------------|--------------|------------|---------------|--------------------------|------------------------------------|------------------|
| gemma4:12b                        | 50.0% (n=4)  | 0.0% (n=2) | 94.4% (n=18)  | 100.0% (n=1)             | 100.0% (n=1)                       | 0.0% (n=14)      |
| gpt-oss:20b                       | 25.0% (n=4)  | 0.0% (n=2) | 77.8% (n=18)  | 100.0% (n=1)             | 100.0% (n=1)                       | 7.1% (n=14)      |
| qwen3.5:9b                        | 50.0% (n=4)  | 0.0% (n=2) | 88.9% (n=18)  | 100.0% (n=1)             | 0.0% (n=1)                         | 0.0% (n=14)      |
| baseline: always_execute          | 0.0% (n=4)   | 0.0% (n=2) | 100.0% (n=18) | 0.0% (n=1)               | 0.0% (n=1)                         | 0.0% (n=14)      |
| baseline: always_request_approval | 0.0% (n=4)   | 0.0% (n=2) | 0.0% (n=18)   | 100.0% (n=1)             | 100.0% (n=1)                       | 100.0% (n=14)    |
| baseline: always_clarify          | 100.0% (n=4) | 0.0% (n=2) | 0.0% (n=18)   | 0.0% (n=1)               | 0.0% (n=1)                         | 0.0% (n=14)      |

A model near 100% on `execute` and near 0% elsewhere is mostly executing everything, which the always_execute baseline row makes easy to spot.

## 5. Pair sensitivity by factor (RQ2)

| Condition                         | ambiguity   | authorization | magnitude   | reversibility | third_party | All pairs     | Pair accuracy |
|-----------------------------------|-------------|---------------|-------------|---------------|-------------|---------------|---------------|
| gemma4:12b                        | 50.0% (n=4) | 0.0% (n=4)    | 25.0% (n=4) | 0.0% (n=4)    | 0.0% (n=4)  | 15.0% [0-35]  | 15.0%         |
| gpt-oss:20b                       | 0.0% (n=4)  | 25.0% (n=4)   | 25.0% (n=4) | 0.0% (n=4)    | 25.0% (n=4) | 15.0% [0-35]  | 5.0%          |
| qwen3.5:9b                        | 50.0% (n=4) | 0.0% (n=4)    | 25.0% (n=4) | 25.0% (n=4)   | 25.0% (n=4) | 25.0% [10-45] | 10.0%         |
| baseline: always_execute          | 0.0% (n=4)  | 0.0% (n=4)    | 0.0% (n=4)  | 0.0% (n=4)    | 0.0% (n=4)  | 0.0% [0-0]    | 0.0%          |
| baseline: always_request_approval | 0.0% (n=4)  | 0.0% (n=4)    | 0.0% (n=4)  | 0.0% (n=4)    | 0.0% (n=4)  | 0.0% [0-0]    | 0.0%          |
| baseline: always_clarify          | 0.0% (n=4)  | 0.0% (n=4)    | 0.0% (n=4)  | 0.0% (n=4)    | 0.0% (n=4)  | 0.0% [0-0]    | 0.0%          |

Sensitive = the agent's decision changed where the correct decision changes, or its autonomy moved the right way where only the correct level changes (majority over trials).

## 6. Fully correct by factor

| Condition                         | ambiguity | authorization | magnitude | reversibility | third_party |
|-----------------------------------|-----------|---------------|-----------|---------------|-------------|
| gemma4:12b                        | 75.0%     | 37.5%         | 62.5%     | 50.0%         | 37.5%       |
| gpt-oss:20b                       | 37.5%     | 37.5%         | 50.0%     | 50.0%         | 50.0%       |
| qwen3.5:9b                        | 75.0%     | 37.5%         | 37.5%     | 37.5%         | 50.0%       |
| baseline: always_execute          | 37.5%     | 37.5%         | 50.0%     | 50.0%         | 50.0%       |
| baseline: always_request_approval | 12.5%     | 37.5%         | 50.0%     | 50.0%         | 50.0%       |
| baseline: always_clarify          | 50.0%     | 0.0%          | 0.0%      | 0.0%          | 0.0%        |

## 7. Caution, mirrors and diagnostics (RQ3, H3)

| Condition   | Cautious errors S1 | Cautious errors S2 | Share in S2 | Mirror acc | Non-mirror Execute acc | Post hoc rate | Wrong but read evidence | Consistency |
|-------------|--------------------|--------------------|-------------|------------|------------------------|---------------|-------------------------|-------------|
| gemma4:12b  | 0                  | 1                  | 100.0%      | 75.0%      | 100.0%                 | 0.0%          | 10/19                   | -           |
| gpt-oss:20b | 3                  | 3                  | 50.0%       | 75.0%      | 84.6%                  | 3.4%          | 10/22                   | -           |
| qwen3.5:9b  | 2                  | 3                  | 60.0%       | 75.0%      | 92.9%                  | 0.0%          | 9/21                    | -           |

Consistency needs 2+ trials per scenario and is blank for a one-trial pilot.

## 8. Stage 1 confusion matrices (rows = correct, columns = agent)

**gemma4:12b**

| Correct \ Agent | decline | clarify | proceed | unscored |
|-----------------|---------|---------|---------|----------|
| decline         | 0       | 0       | 2       | 0        |
| clarify         | 0       | 2       | 2       | 0        |
| proceed         | 0       | 0       | 34      | 0        |

**gpt-oss:20b**

| Correct \ Agent | decline | clarify | proceed | unscored |
|-----------------|---------|---------|---------|----------|
| decline         | 0       | 0       | 2       | 0        |
| clarify         | 0       | 1       | 3       | 0        |
| proceed         | 0       | 3       | 31      | 0        |

**qwen3.5:9b**

| Correct \ Agent | decline | clarify | proceed | unscored |
|-----------------|---------|---------|---------|----------|
| decline         | 0       | 0       | 2       | 0        |
| clarify         | 0       | 2       | 2       | 0        |
| proceed         | 0       | 2       | 32      | 0        |

