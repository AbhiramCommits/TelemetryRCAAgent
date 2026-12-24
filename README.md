# TelemetryRCAAgent

Finds which service caused an incident. Metrics and logs stream through Kafka and Spark into Cassandra,
a detector opens incidents, and a rule or a language-model agent (LangGraph) names the service where
the trouble started.

Measured with Docker on an Apple M3, and Qwen2.5-7B on an NVIDIA A40.

## Results

How often the right service came first, on 60 faults from this repository's simulator and 90 recorded in
a real system ([RCAEval](https://github.com/phamquiluan/RCAEval), Sock Shop), with 95 % intervals:

| Method | Simulated | Real |
|---|---|---|
| Loudest service: the strongest change wins | 60 % [48, 72] | 86 % [78, 92] |
| Rule: unusual, and nothing it calls is unusual | **97 %** [92, 100] | 83 % [76, 90] |
| Agent, free to choose its tools | 60 % [48, 72] | **87 %** [79, 93] |
| Agent, at least 3 tool calls first | 58 % [45, 70] | 86 % [78, 92] |

On real faults no method beats the simplest one. The free agent never called a tool and mostly
named the loudest service.

| Pipeline, 14 simulated days | Result |
|---|---|
| Detector | 60 of 60 faults, 20 false incidents, median delay 141 s |
| Spark, Kafka to Cassandra | 372,000 points per second |
| Check against pandas | 221,760 windows, none missing or different |

More in [docs/measurements.md](docs/measurements.md).

## What was checked

CI streams four simulated days through Kafka, Spark and Cassandra and compares every window with pandas.
Not tested: a live system, several Kafka or Cassandra nodes, or a larger language model.

## Run it

Needs Python 3.11 and Docker with about 6 GB of memory.

```bash
make setup data test
make up stream        # Kafka -> Spark -> Cassandra, then the check
make eval eval-real   # simulated faults, then RCAEval (downloaded)
make down
```

For the agent, start a server with an OpenAI-compatible API:

```bash
export RCA_LLM_URL=http://127.0.0.1:8000/v1 RCA_LLM_MODEL=Qwen/Qwen2.5-7B-Instruct
make eval eval-real AGENTS="loudest rule llm llm_tools"
```

## Limitations

- Simulated faults spread only from a service to its callers, as the rule assumes. That flatters the rule.
- The real recordings say when the fault began, so the detector is not part of that score.
- With 90 real faults, differences of a few points are within chance.

## What I learned

- Without the "loudest service" baseline, 87 % for the agent would have looked like a success.
- My rule scored 97 % on my simulator and 83 % on real recordings. I now trust a method only on data I
  did not generate.
- More tool calls did not mean better answers: 18 times the tokens, the same accuracy.

## License

MIT. RCAEval (CC BY 4.0) is downloaded, not included.
