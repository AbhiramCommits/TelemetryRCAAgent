# Measurements

Docker on an Apple M3 (Kafka 3.9, Spark 3.5, Cassandra 4.1); Qwen2.5-7B on an NVIDIA A40. The numbers
come from the files in [`results/`](../results).

## Root cause

Two sets of faults: 60 injected by this repository's simulator (11 services, 14 days),
and 90 recorded in a real system, the Sock Shop from [RCAEval](https://github.com/phamquiluan/RCAEval)
(RE2-SS, CC BY 4.0). Share of faults where the right service came first, with 95 % intervals:

| Method | Simulated, first | In top 3 | Real, first | In top 3 |
|---|---|---|---|---|
| Loudest service: the strongest change wins | 60 % [48, 72] | 80 % | 86 % [78, 92] | 98 % |
| Rule: unusual, and nothing it calls is unusual | **97 %** [92, 100] | **97 %** | 83 % [76, 90] | 96 % |
| Agent, free to choose its tools | 60 % [48, 72] | 77 % | **87 %** [79, 93] | 94 % |
| Agent, at least 3 tool calls first | 58 % [45, 70] | 82 % | 86 % [78, 92] | 93 % |

Free to choose, the model never called a tool. On the real faults it named the loudest service in 83 of
90 cases. Made to call tools, it used 6 to 7 per case and read 18,000 tokens instead of 1,000, with no
better result. Of the 20 harmless traffic surges it recognised 6 when free and none with tools; the rule
recognised all 20. Seven of its replies in each set were unusable with tools, none without.

The GPU was shared with other jobs, so the seconds per case in the result files are only a rough guide.

## Detection

Simulated faults (thresholds set on a fault-free day):

| Detector | Faults found | False incidents | Precision | Median delay |
|---|---|---|---|---|
| Normal value for the time of day | 60 of 60 | 20 | **0.75** | 141 s |
| Neural forecaster (causal convolutions) | 59 of 60 | 32 | 0.65 | 140 s |
| Both | 59 of 60 | 32 | 0.65 | 140 s |

The forecaster made detection worse, so the simple baseline is the one that opens incidents. Its
20 false incidents are all harmless traffic surges, and the rule recognises every one as such. On the real
recordings the same limit fires in all 90 faults but also in 47 of 90 quiet periods; a limit of 20
instead of 4 still catches all 90, with 10 false alarms.

## Streaming

Simulated metrics (14 days of data, replayed as fast as possible):

| Step | Result |
|---|---|
| Producer to Kafka | 6,652,800 metric points, 321,000 per second |
| Spark, Kafka to Cassandra | 372,000 points per second, no late rows |
| Check against pandas | 221,760 windows: none missing, none extra, equal to 14 digits |
| Cassandra writes | 10,600 windows per second (one node, Python client) |
| Cassandra reads, 1 hour / 24 hours | median 2.8 / 25 ms, 95th percentile 6.0 / 119 ms |

## Checks

- CI starts Kafka, Spark and Cassandra, streams four simulated days, and compares every window with pandas.
- Detection and the rule give identical results from Cassandra and from SQLite.
- The agent never falls back to the rule. An unusable answer counts as wrong.
- The simulator was made harder once, because the simplest detector scored 100 % on its first
  version. It has not been changed since.
- Not tested: a live system, more than one Kafka or Cassandra node, or a larger language model.
