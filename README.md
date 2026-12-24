# evalrecount

Re-run a published benchmark score on your own machine. Get a verdict with a stated error limit.

You give it a published record that lists the result of every question, and a local copy of the model. It re-runs questions in a random order, compares each result with the record, and stops when the evidence is enough.

## What does a 4-bit file cost?

[AlElG](https://huggingface.co/AlElG), an independent evaluator, measured LFM2.5-230M at 40.00% on IFBench and published every result. The maker's own card says 38.40%. Here are three files of that model against AlElG's record, on one laptop, all 300 questions:

| File | Re-run | Verdict |
|---|---|---|
| Full, 16-bit | 41.67% | HOLDS |
| 8-bit (Q8_0) | 41.67% | HOLDS |
| 4-bit (Q4_0) | 37.00% | NOT REPRODUCED ON THIS STACK |

The 4-bit file is 4.7 points below the full one, with a 95% interval from 0.5 to 8.9. Its verdict is right at the limit: one more right answer would have given HOLDS. This is one model and one benchmark. Each row is one command:

```
evalrecount audit AlElG/LFM2.5-230M-IFBench --model LiquidAI/LFM2.5-230M-GGUF/LFM2.5-230M-Q4_0.gguf --full --out q4.json
```

`evalrecount compare full.json q4.json` prints the difference. The receipts are in [examples](examples).

## Try it

```
uv venv env --python 3.12
uv pip install --python env . llama-cpp-python==0.3.38 --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/vulkan
env/Scripts/evalrecount audit open-llm-leaderboard-old/details_Qwen__Qwen2-0.5B --model mradermacher/Qwen2-0.5B-GGUF/Qwen2-0.5B.Q8_0.gguf
env/Scripts/evalrecount verify receipt.json open-llm-leaderboard-old/details_Qwen__Qwen2-0.5B
```

This wheel runs on Vulkan GPUs and on plain CPUs, on Windows and Linux. On a Mac with Apple silicon, put `metal` in place of `vulkan` in the address. Outside Windows the programs are in `env/bin`. So far the tool has run on Windows 11 only. Linux and macOS are not tried yet.

On a laptop with an integrated GPU this took 3 minutes from an empty folder, downloads included. It printed:

```
Qwen/Qwen2-0.5B on ARC-Challenge: announced 31.91%, log mean 31.91%, 1172 items
not stated in the record: model revision, hash of the weights, answer key
model file: not checked, because the record gives no hash of the weights
...
re-run: 31 of 117 items passed, 72 s
VERDICT HOLDS, SAME MODEL after 117 of 1172 items -> receipt.json
```

The record has 30 of the same 117 questions right, and only one result differs. The verdict compares question by question, so 117 were enough.

For a model newer than the Python bindings, download a [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases) and add `--llama-server path/to/llama-server`.

## What it can read

- **IFEval and IFBench item logs** with a hash for every prompt, in three layouts. All ten IFEval and IFBench runs that [AlElG](https://huggingface.co/AlElG) published in December 2026 can be read, for example `AlElG/LFM2.5-230M-IFBench`. Add `:on` or `:off` when one dataset holds two runs.
- **ARC-Challenge logs of the first Open LLM Leaderboard**, from 2023 and 2024.

`evalrecount check RECORD` reads a record without a model. It says whether the announced score is the mean of the log, and which facts the record leaves out.

## What it says

| Verdict | Meaning |
|---|---|
| HOLDS | A full re-run on this machine would score more than the announced score minus 3 points. |
| NOT REPRODUCED ON THIS STACK | It would not. This does not show that the announced score was wrong on the publisher's machine. |
| CANNOT TELL | Not enough evidence. |
| CANNOT RE-RUN | The tool refused the record and says why, for example because the announced score does not match its own log. |

HOLDS and NOT REPRODUCED are each wrong because of item sampling at most 5% of the time, for one audit of one score. The test is the betting test for sampling without replacement of [Waudby-Smith and Ramdas](https://arxiv.org/abs/2010.09686). The 5% does not cover many audits together, and it says nothing about other machines.

HOLDS does not rank models. Two models with scores two points apart can both hold.

Facts that the record leaves out are listed, and the audit goes on with what the publisher's own files say.

The old leaderboard logs also hold log-probabilities. For those the tool adds SAME MODEL or DIFFERENT MODEL. That limit was set by experiment. On models it had not seen, it was wrong for 3 of 82 repeated runs and 4 of 102 pairs of different models. Those were leaderboard logs against each other. Only Qwen2-0.5B was tried on llama.cpp.

## Before anything runs

It compares your file with the original checkpoint named in the record, tensor by tensor, while it downloads.

| Model file | Meaning |
|---|---|
| FAITHFUL COPY | Every tensor matches to within 16-bit rounding. |
| COMPRESSED OR CLOSELY RELATED | Every tensor has a partner, but values differ by more than rounding. A 4-bit file gets this. So can a fine-tune. |
| NOT THE RECORDED MODEL | The audit stops here. |
| COULD NOT COMPARE | The tool does not know how this architecture names its tensors. The audit goes on, and the receipt says so. |

If the record gives no hash of the weights, the tool says the file was not checked. Checkpoints split over several files are not checked yet.

It also stops if the announced score is not the mean of the log, if a question is missing or repeated, if the prompt template or the question file differs from the record, or if the log was published today, because its order is not known before the next midnight UTC.

## Why the order cannot be chosen

The order comes from the hash of the log and one public [drand](https://drand.love) value: the first after the midnight UTC that follows the log's publication. The author of the log could not know it, as long as the commit date is true. Every checker of the same log gets the same order, today or in a year. The [receipt](docs/receipt.md) names the round, so anyone can derive the order again. `--offline` uses a local random value instead, and `verify` then refuses the receipt unless you pass `--accept-offline`.

A checker can still hide an audit they did not like. No tool can see that.

## What it cannot see

- A model that was trained on the questions.
- Which model the publisher really ran, when the record holds no log-probabilities. The tool checks your file, not theirs. A different model with the same score gets HOLDS.
- Padding smaller than the 3-point margin.
- A receipt invented by the checker. A second person has to run the audit.

How many questions an audit needs varies. In the examples, HOLDS took 105, 181 and 243 of 300 on IFBench, 181 of 541 on IFEval and 117 of 1,172 on ARC-Challenge. The 4-bit file took all 300.

## License

Apache-2.0. The IFEval and IFBench evaluators in `evalrecount/_vendor` are unmodified and keep their own notices. See [NOTICE](NOTICE).
