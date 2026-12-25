# evalrecount

Re-run a published benchmark score on your own machine. Get a verdict, and a limit on how often such a verdict is wrong.

You name a record, which is a published score with the result of every question, and a model file. The tool re-runs the questions in a random order, compares each result with the record, and stops when the evidence is enough.

## How much score does a 4-bit file lose?

[AlElG](https://huggingface.co/AlElG), an independent evaluator, measured LFM2.5-230M at 40.00% on [IFBench](https://github.com/allenai/IFBench), a test of following instructions, and published every result. The maker's own card says 38.40%. Here are three files of that model against AlElG's record, on one laptop, all 300 questions:

| File | Re-run | Verdict |
|---|---|---|
| Full, 16-bit | 41.67% | HOLDS |
| 8-bit (Q8_0) | 41.67% | HOLDS |
| 4-bit (Q4_0), 16 questions at a time | 37.00% | NOT REPRODUCED ON THIS STACK |
| 4-bit (Q4_0), 8 questions at a time | 37.33% | HOLDS |

The 4-bit file is right at the limit, where one answer decides the verdict. Changing how many questions run at the same time was enough to change one. When that is so, the tool prints "close call". The 4-bit file scored 4.7 and 4.3 points below the full one, with 95% intervals from 0.5 to 8.9 and from -0.1 to 8.8. So 300 questions do not settle how much it loses. The full and the 8-bit file ran 16 questions at a time. This is one model and one benchmark. The commands are under [Check a file of your own](#check-a-file-of-your-own), and the receipts are in [examples](examples).

## Try it

You need [git](https://git-scm.com) and [uv](https://docs.astral.sh/uv/getting-started/installation/). These commands are the same in PowerShell and in a Linux or macOS shell.

```
git clone https://github.com/KobkoonCoding/evalrecount
cd evalrecount
uv venv --python 3.12
uv pip install . llama-cpp-python==0.3.38 --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/vulkan
uv run --no-sync evalrecount audit open-llm-leaderboard-old/details_Qwen__Qwen2-0.5B --model mradermacher/Qwen2-0.5B-GGUF/Qwen2-0.5B.Q8_0.gguf
uv run --no-sync evalrecount verify receipt.json open-llm-leaderboard-old/details_Qwen__Qwen2-0.5B
```

`vulkan`, at the end of the `uv pip install` line, has to fit your machine:

| Machine | Last word of the address |
|---|---|
| Windows | `vulkan` |
| Linux with a GPU (Intel, AMD or NVIDIA) | `vulkan` |
| Linux without a GPU, or on ARM | `cpu` |
| Mac with Apple silicon | `metal` |

To leave the GPU out on Windows, keep `vulkan` and add `--gpu-layers 0` to the `audit` command. The `cpu` build for Windows needs a processor with AVX-512 and crashes without it. On Linux the Vulkan build also needs the system library `libvulkan.so.1`, which Debian and Ubuntu ship as `libvulkan1`. There is no ready-made build for Intel Macs.

**Scores have been recounted on Windows 11 and on one Linux server without a GPU.** The tests also pass on macOS, but they do not run a model. If it breaks on your system, please open an issue.

`audit` re-runs a score that the first Open LLM Leaderboard published in 2024. On a laptop with an integrated GPU, all six lines took 3 minutes, downloads included, and 7 minutes while the laptop was busy with other work. `audit` printed:

```
Qwen/Qwen2-0.5B on ARC-Challenge: announced 31.91%, log mean 31.91%, 1172 items
not stated in the record: model revision, hash of the weights, answer key
model file: not checked, because the record gives no hash of the weights
engine: llama-cpp-python 0.3.38, GPU layers: 99
...
re-run: 31 of 117 items passed, 72 s
log-probabilities against the log: SAME MODEL
VERDICT HOLDS after 117 of 1172 items -> receipt.json
```

The record has 30 of the same 117 questions right, and only one result differs. The verdict compares question by question, so 117 were enough.

`verify` checks the receipt without the model: the questions are the ones the random order gives, and the verdict follows from the answers listed.

The downloads are 90 MB of packages on Windows and a model of 531 MB. To clean up, delete the cloned folder. Models, logs and word tables are in `evalrecount-data` inside it. The packages also stay in uv's own cache, which `uv cache clean` empties for all your projects.

## The same score on another machine

Both runs below used the same model file and the same questions, in the same order. The laptop has an integrated GPU. The Linux server used 6 processor threads and no GPU.

| Score | Laptop | Linux server | Questions with another result |
|---|---|---|---|
| LFM2.5-230M on IFBench, 300 questions | 125 right, HOLDS | 125 right, HOLDS | 0 |
| Qwen2-0.5B on ARC-Challenge, first 117 questions | 31 right, HOLDS after 117 | 29 right, HOLDS after 208 | 2 |

In the IFBench run 21 answers had different words, and none of them changed the result. The receipts are in [results/linux](results/linux).

The runs on the Linux server were supported by the Erawan HPC Project, Information Technology Service Center (ITSC), Chiang Mai University, Chiang Mai, Thailand.

## Old scores drawn at random

These six come from the 200 sets drawn at random from the first Open LLM Leaderboard, the smallest downloads first. Nine were planned, and six were done when the time set in advance was up. All ran on the laptop from ready-made Q8_0 files.

| Model | Announced on ARC-Challenge | Verdict | Log-probabilities |
|---|---|---|---|
| boomer-1b | 22.78% | HOLDS | SAME MODEL |
| TinyMistral248M-Instruct | 24.74% | HOLDS | DIFFERENT MODEL |
| Qwen1.5-0.5B-Chat_llamafy | 30.63% | HOLDS | SAME MODEL |
| TinyLlama-1.1B-Remix-V.2 | 33.19% | HOLDS | DIFFERENT MODEL |
| csg-wukong-1B-sft-dpo | 33.70% | HOLDS | SAME MODEL |
| coven_tiny_1.1b_32k_orpo | 37.20% | HOLDS | SAME MODEL |

- The first two are at guessing level, where almost any file holds.
- The weights of TinyLlama-1.1B-Remix-V.2 were replaced on 6 January 2024, one day after the leaderboard measured them. Its owner kept the old file next to the new one.
- Why TinyMistral248M-Instruct differs is not settled. Its settings ask for a sliding window of 32 tokens, which the engine may not apply.
- These are small models, so they say nothing about how often larger ones hold. The receipts are in [results/random](results/random).

## Check a file of your own

The record is the name of a dataset on Hugging Face. The model is a GGUF file on your machine, or `owner/repo/file` on Hugging Face. This is the first 4-bit row of the table at the top. For the second, add `--slots 8`.

```
uv run --no-sync evalrecount audit AlElG/LFM2.5-230M-IFBench --model LiquidAI/LFM2.5-230M-GGUF/LFM2.5-230M-Q4_0.gguf --full --out receipt-q4.json
```

`--full` runs every question, also after the verdict is clear. For the full file, all 300 took 9 minutes on an idle laptop. A busy one needs longer. For a quick look, use `--max-items 20` in its place. `evalrecount audit --help` lists the other options.

Two full receipts for one record can be compared:

```
uv run --no-sync evalrecount compare examples/LFM2.5-230M-IFBench.F16.json examples/LFM2.5-230M-IFBench.Q4_0.json
```

For a model newer than the Python bindings, download a [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases) and add `--llama-server path/to/llama-server`.

## Share a receipt

So far every run is the author's own, on a Windows laptop and a Linux server. If you recount a score, please [open an issue](https://github.com/KobkoonCoding/evalrecount/issues/new?template=receipt.md) and attach your receipt, whatever the verdict. A run that broke is just as useful. Anyone can check your receipt with `verify`.

## Check these results without a model

```
uv run --no-sync python reproduce.py
```

It prints each re-run with the receipt it comes from, and simulates 30,000 audits of a score that sits exactly on the limit. It needs no network, and takes less than a minute on a laptop.

## What it can read

- **IFEval and IFBench item logs** with a hash for every prompt. All ten IFEval and IFBench runs that [AlElG](https://huggingface.co/AlElG) published in December 2026 can be read, for example `AlElG/LFM2.5-230M-IFBench`. When one dataset holds a run with thinking and one without, add `:on` or `:off` to its name.
- **ARC-Challenge logs of the first Open LLM Leaderboard**, from 2023 and 2024. Of 200 sets drawn at random from the 7,055 that are public, it can read 180. In all 180 the announced score matches its own log. The list is in [results/coverage.json](results/coverage.json).

`uv run --no-sync evalrecount check RECORD` reads a record without a model. It says whether the announced score is the mean of the log, and which facts the record leaves out.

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

The old leaderboard logs also hold log-probabilities. For those the tool adds SAME MODEL or DIFFERENT MODEL. That limit was set by experiment. On models it had not seen, it was wrong for 3 of 82 repeated runs and 4 of 102 pairs of different models. Those were leaderboard logs against each other. On llama.cpp only the models in the tables above were tried.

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
- Whether a score at guessing level means anything. With four choices, almost any model file scores near 25%, so a score near 25% holds for almost any file. For the old leaderboard logs, read the line about log-probabilities too.
- Which side of the limit a score is on when one or two answers decide it. Another batch size or machine can change those.
- A receipt invented by the checker. A second person has to run the audit.

How many questions an audit needs varies. In the examples, HOLDS was clear after 105, 181 and 243 of 300 questions on IFBench, 181 of 541 on IFEval and 117 of 1,172 on ARC-Challenge. All but the last then ran to the end because of `--full`. The two runs of the 4-bit file needed all 300.

## License

Apache-2.0. The IFEval and IFBench evaluators in `evalrecount/_vendor` are unmodified and keep their own notices. See [NOTICE](NOTICE).
