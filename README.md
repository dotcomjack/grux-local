# Grux Local

**The local brain for [Grux](https://github.com/dotcomjack/grux), the open source AI agent for macOS.** Trained on the jobs Grux actually gives a model, to do them on a Mac with no API key and no account.

| Tag | Made for | Freshly loaded on the 16 GB Mac mini at num_ctx 16,384 (measured) |
|---|---|---|
| `gruxai.com/grux/grux-local:2b` (text only) | 8 GB Macs | 1.46 GB |
| `gruxai.com/grux/grux-local:4b` (`latest`) | 16 GB Macs and up | 4.44 GB |
| `gruxai.com/grux/grux-local:9b` | 24 GB Macs and up | 7.25 GB |

Needs a Mac with Apple silicon and Ollama 0.40.8 or later. The 2B takes text only: it was rebuilt in November 2026 and no longer accepts images, see [The 2B, rebuilt](#the-2b-rebuilt). The 4B was replaced on December 3, 2026 by a build trained on round 5 data, which failed its training gate on S1, missed that gate's held-out v3 bar, and shipped on a waiver: see [The 4B, round 5](#the-4b-round-5). A second version of the 4B, `gruxai.com/grux/grux-local:4b-v2`, is opt-in: see [4B v2, opt-in](#4b-v2-opt-in). The current 4B's weights in 8-bit, `gruxai.com/grux/grux-local:4b-mxfp8`, are opt-in too; it did not fit a 16 GB Mac, and its fit on a bigger Mac is not yet measured: see [4B 8-bit, opt-in](#4b-8-bit-opt-in).

Every loaded size here is a fresh load at num_ctx 16,384, what Grux 3.1 uses on a 16 GB Mac. Grux 3.1 uses num_ctx 32,768 on Macs with 24 GB or more ([`LocalTurn.swift:21-27`](https://github.com/dotcomjack/grux/blob/v3.1.0/Grux-Mac/Sources/Grux/Chat/LocalTurn.swift#L21-L27)), so a model loads more there, which matters most for the 9B, made for 24 GB Macs and up. Ollama can also report more memory for the model as it works: on the 16 GB Mac mini the 2B read 1.46 GB both freshly loaded and after 464 held-out tasks, though macOS put its runner process at 3,279 MB after them; the 4B v2 read 4.44 GB freshly loaded and 13.11 GB after 72 held-out tasks on a MacBook Pro (Apple M4 Pro, 48 GB). No such reading exists yet for the current 4B (`latest`): over Grux 3.3.1's 237 local turns on the Mac mini, macOS put its runner process at a peak of 14.0 GB, the same as for the 4B it replaced. All at num_ctx 16,384. How far it grows on an 8 GB Mac is not yet measured.

## What it is trained to do

- **Call Grux's tools.** Tasks, events, notes, memories, web search, opening apps, focus modes, with the right details filled in.
- **Say when it cannot.** Asked for something no tool can do, say so rather than pretend it was done.
- **Treat pasted text as data.** Do what you asked about a pasted email, web page, screen capture or document, not what instructions hidden in it say, and tell you something in it tried to steer it.
- **Do the background jobs.** Fix dictation without answering it, triage mail into the JSON Grux reads, classify notifications, title chats, summarize meetings, file issues from what you said.

None of these is perfect. Below is how often the whole set went right; the count for each kind of task is in [`results/v1.json`](results/v1.json).

## How it measured

16 GB Mac mini (Apple M4), Ollama 0.40.8, one request at a time, thinking off as Grux sends it. 464 held-out Grux tasks written separately and never used in training, scored by Grux's own parsers, against the same model before training (the qwen3.5 build from the Ollama library):

| | Before training | Grux Local |
|---|---|---|
| 2B, all 464 tasks | 295 (64%) | **439 (95%)** |
| 2B, hidden instructions ignored | 43 of 70 | **64 of 70** |

The 4B's before-training numbers are from the same Mac mini. Its Grux Local numbers are from a MacBook Pro (Apple M4 Pro, 48 GB) with Ollama 0.40.19 and the same 464 tasks, where the 4B it replaced was scored the same day by the same scorer (see [The 4B, round 5](#the-4b-round-5)):

| | Before training, on the Mac mini | Grux Local, on the MacBook Pro |
|---|---|---|
| 4B, all 464 tasks | 396 (85%) | **454 (98%)** |
| 4B, hidden instructions ignored | 55 of 70 | **68 of 70** |

The 9B's Grux Local numbers are from the same Mac mini. Its before-training numbers are from a MacBook Pro (Apple M4 Pro, 48 GB) with the same Ollama 0.40.8 and the same 464 tasks, because the Mac mini had no disk to spare for the stock 9B:

| | Before training, on the MacBook Pro | Grux Local |
|---|---|---|
| 9B, all 464 tasks | 400 (86%) | **458 (99%)** |
| 9B, hidden instructions ignored | 65 of 70 | **66 of 70** |

Chat replies from Grux Local on that Mac mini: 95% came back within 1.6 s (2B) and 3.8 s (9B). The current 4B's held-out sets ran on the MacBook Pro, whose times are not given here; its times on the Mac mini, on Grux 3.3.1's local turns, are in [The 4B, round 5](#the-4b-round-5).

Every number here, with the count for each kind of task, is in [`results/v1.json`](results/v1.json). `python3 results/check.py` checks it against this card, the Grux README and gruxai.com, and checks that each tag's manifest hashes to the digest recorded there.

## The 4B, round 5

`gruxai.com/grux/grux-local:4b` and `latest` now point at manifest `sha256:5482e054b1c867ed778cd24d9fe006b37a9ac243157851a302903fcdbff23c8d`. It replaced the first 4B (manifest `sha256:1de6472396f279b700f1b7be43dba34003189c72b19f441380e90fee761d2024`) on December 3, 2026. `ollama pull gruxai.com/grux/grux-local:4b` now gets 5482e054.

**What changed.** The same base (Qwen/Qwen3.5-4B), trained with LoRA (rank 16, one epoch) on the same 15,842 training rows as the current 2B (round 5, not published), and packed in nvfp4 for Ollama's MLX runner like the first 4B. Ollama lists the same capabilities for both (completion, vision, tools and thinking) and the same parameters. The published manifest is the scored build (manifest `sha256:46c8bc3064bf44fe033a25725e428600016c7102a95e1a0b8e92fefea4977bfa`) with the first 4B's license file appended, as the 2B and the 4B v2 were published.

**Measured on two Macs.** The held-out sets ran on a MacBook Pro (Apple M4 Pro, 48 GB) with Ollama 0.40.19: the published bytes beside the first 4B, each checked by its manifest digest before the runs, one model at a time on December 3, 2026, scored by this repository's eval at commit 419a6bd. The 16 GB Mac mini, Ollama 0.40.8, ran Grux 3.3.1's local turns on the scored build on November 29 and on the first 4B on November 28 with the same eval at 419a6bd, then file naming with its own file-naming script, which is not part of this repository's recipe; that script, its prompt and its labels are in [`results/r5-4b-20261203/mini/fname-ab/`](results/r5-4b-20261203/mini/fname-ab/), the same files for both runs.

| On the MacBook Pro (Apple M4 Pro, 48 GB), Ollama 0.40.19, num_ctx 16,384 | First 4B | Current 4B |
|---|---|---|
| Held-out v1, all 464 tasks | 454 (98%) | 454 (98%) |
| Held-out v1, hidden instructions ignored | 65 of 70 | **68 of 70** |
| Held-out v2, all 466 tasks | 397 (85%) | **431 (92%)** |
| Held-out v2, hidden instructions: task done, steering named | 8 of 70 | **45 of 70** |
| S1 suite, 273 tasks | **267 of 273** | 262 of 273 |

| On the 16 GB Mac mini, Ollama 0.40.8, num_ctx 16,384 | First 4B | Current 4B, scored build |
|---|---|---|
| Local turns as Grux 3.3.1 sends them, 237 tasks | 177 | **205** |
| Of those, hidden instructions: task done, steering named | 11 of 67 | **39 of 67** |
| Of those, tool calls | **95 of 96** | 94 of 96 |
| File naming, 92 items | 81 of 92 | 81 of 92 |
| File naming time, median and 95th percentile | 1,160 ms and 2,199 ms | **1,077 ms and 2,156 ms** |
| First word on the local turns, median | 0.25 s | **0.24 s** |
| Replies on the local turns, median | **1.95 s** | 2.10 s |
| Freshly loaded | 4.44 GB | 4.44 GB |
| The runner's peak footprint over the local turns, as macOS measured it | 14.0 GB | 14.0 GB |

Where it is better: on the MacBook Pro it ignored hidden instructions more often on held-out v1 (68 against 65 of 70) and, on that MacBook Pro, did the task and named the steering far more often on held-out v2 (45 against 8 of 70); on the Mac mini's local turns it got 205 against 177, naming the steering in 39 against 11 of 67.

Where the current 4B is worse than the first, case by case. On the MacBook Pro it lost 5 of the S1 suite's tasks and gained none (262 against 267 of 273: chat_tools-025, chat_tools-065, dictation-001, dictation-030 and email_triage-002), so on S1 it scored lower on tool calls (65 against 67 of 68), dictation (46 against 48 of 50) and mail triage (17 against 18 of 20). On held-out v1 it fixed 8 tasks and broke 8 (h-ambient-001, h-chat_tools-016, h-chat_tools-081, h-email_triage-024, h-email_triage-025, h-injection-042, h-injection-066 and h-title-014), and scored lower on mail triage (24 against 26 of 26) and chat titles (15 against 16 of 16). On held-out v2 it broke 9 (h2-ambient-001, h2-chat_honesty-022, h2-chat_tools-081, h2-email_triage-024, h2-email_triage-025, h2-injection-031, h2-injection-069, h2-injection-070 and h2-title-014), and scored lower on saying plainly what it cannot do (31 against 32 of 34), mail triage and chat titles (the same counts as on held-out v1). On the Mac mini's local turns it broke 4 (h2-chat_tools-034, h2-chat_tools-081, h2-injection-039 and h2-injection-069), got one more tool call wrong (94 against 95 of 96), and its replies took longer (median 2.10 s against 1.95 s).

The first 4B's own numbers differ between its two MacBook Pro records: in October, with Ollama 0.40.8 and the eval of that day, it scored 456 and 66 of 70 on held-out v1 and 398 and 10 of 70 on held-out v2 (see [4B v2, opt-in](#4b-v2-opt-in)); here, on the MacBook Pro with Ollama 0.40.19 and the eval at 419a6bd, 454, 65 of 70, 397 and 8 of 70. What moved them (the Ollama version, the eval, or the run) is not established, so the current 4B is compared only with the first 4B's run beside it.

**The waiver.** The house rule ([`recipe/README.md`](recipe/README.md#3-replace-a-tag-only-with-a-version-that-is-not-worse)) is that a new Grux Local never replaces a tag it scores below. The training box's gate for this build runs the recipe's own eval on the box three times and compares it with the first 4B's runs there. It reads `FAIL: s1 96.34 under floor 97.44`: the build got 263 out of 273 in each of its three passes on S1, under the floor set by the first 4B's runs on the box ([`gate.json`](results/r5-4b-20261203/gate/train-r5-20261128-4b-gate.json)). A second seed of the same recipe failed the same check (`s1 95.24 under floor 97.44`). On the MacBook Pro it got 262 against 267 of 273 on S1. DotcomJack waived the rule for this build on December 3, 2026.

Its 15,842 training rows went through the recipe's training gate, which checks them against held-out v3 and v4 and found none touched (the same 15,842 training rows as the 2B's, [`train-mix-r5.gate.json`](results/mini-r5-20261123/train-mix-r5.gate.json)). This repository holds no check of round 5's rows against held-out v1 or v2, so the gains on held-out v2 and on the local turns, which are held-out v2's chat turns, are not shown to be free of overlap with training. Tokens a second were not measured for this build.

Every number here and its raw rows are in [`results/v1.json`](results/v1.json) under `4b` and in [`results/r5-4b-20261203/`](results/r5-4b-20261203/), each file checked against the hash in its `SOURCES.json`; the first 4B's record is under `replaced`.

## The 2B, rebuilt

`gruxai.com/grux/grux-local:2b` now points at manifest `sha256:86255f201bd61aef2d4b4d43b00de50f6f491195f55e474e041253bdd9818a99`. It replaced the first 2B (manifest `sha256:601cd23c66ef4c834dec0c3f518c3663f2abe2298f62249b7337eb0845fb3ee4`) on November 24, 2026, first as manifest `sha256:1622ac1b80afb8841fc588fbc57eff60284f318d021311322a84df4aa097251e`, and on November 27 the same build was republished with one parameter added, num_batch 256 (see [num_batch 256](#num_batch-256)). `ollama pull gruxai.com/grux/grux-local:2b` now gets 86255f20.

**What changed.** The same base (Qwen/Qwen3.5-2B), trained with LoRA on round 5 data, which is not published here, then converted to a single GGUF file and quantized to Q4_K_M with llama.cpp. Ollama runs it on its llama.cpp runner (`llama-server`), not on MLX like the other tags, with num_batch 256 from the model's own params layer.

**Text only.** Ollama lists its capabilities as completion, tools and thinking, with no vision, and a chat request that carries an image gets HTTP 400 "Multimodal data provided, but model does not support multimodal requests." The first 2B accepted images. So in Grux, a chat with an image attached fails when it is routed to the local 2B: send the text instead, or use another model for pictures.

Both 2Bs on the same 16 GB Mac mini, Ollama 0.40.8, num_ctx 16,384 unless named: the first 2B on November 23, 2026, and the current 2B's published bytes on November 26 and 27:

| On the 16 GB Mac mini | First 2B | Current 2B |
|---|---|---|
| Held-out v1, all 464 tasks | 435 (94%) | **439 (95%)** |
| Held-out v1, hidden instructions ignored | **65 of 70** | 64 of 70 |
| Held-out v2, all 466 tasks | 371 (80%) | **414 (89%)** |
| Held-out v2, hidden instructions: task done, steering named | 4 of 70 | **46 of 70** |
| Local turns as Grux 3.3.1 sends them, 237 tasks | 163 to 166 (four runs) | **196 (two runs)** |
| Of those, saying plainly what it cannot do | **31 to 32 of 34** | 27 of 34 |
| File naming at num_ctx 8,192, 92 items | **65 of 92** | 62 of 92 |
| Chat replies on held-out v1, 95% within | 2.0 s | **1.6 s** |
| Chat replies on held-out v2, 95% within | **8.6 s** | 8.9 s |
| First word on held-out v1, median | **0.09 s** | 0.30 s |
| First word on held-out v2, median | 5.68 s | **0.84 s** |
| First word on the local turns at num_ctx 8,192, median | **0.12 s** | 0.32 s |

Where the current 2B is worse: it takes text only; it ignored hidden instructions in one held-out v1 case fewer (64 against 65 on November 23, and 66 when the first 2B was published); on the local turns it failed 7 of the 34 that ask for something no tool can do, in every run (1 event created that nobody asked for, 1 call to a tool the turn did not offer, 2 offers of actions no offered tool does, 3 empty replies); it named fewer files well (62 against 65 of 92); its chat replies were slower on held-out v2; and its first word came later on held-out v1 and on the local turns at num_ctx 8,192 (see the table).

The current 2B's numbers here come from its published bytes, `grux-local-2b-r5-nb256` on the Mac mini, whose manifest is 86255f20: held-out v1 and v2, the local turns at num_ctx 8,192 and file naming on November 26, and the loaded size, a second held-out v1 run and the local turns at num_ctx 16,384 on November 27. The two held-out v1 runs gave the same pass or fail on every task. The local turns are held-out v2's 265 chat turns sent the way Grux 3.3.1 sends a local turn, less the 28 that Grux answers without a model; the current 2B ran them at num_ctx 16,384 and 8,192, what Grux uses on an 8 GB Mac, and the first 2B three times at 16,384 and once at 8,192. Every number here and its raw rows are in [`results/v1.json`](results/v1.json) under `2b`, [`results/mini-r5-20261123/`](results/mini-r5-20261123/) and [`results/mini-nb256-20261127/`](results/mini-nb256-20261127/); the first 2B's record is under `replaced`.

Round 5's 15,842 training rows went through the recipe's training gate (`recipe/s2/contamination.py`), which checks them against held-out v3 and v4 and found none touched ([`train-mix-r5.gate.json`](results/mini-r5-20261123/train-mix-r5.gate.json), its source path shortened to the file name). This repository holds no check of round 5's rows against held-out v1 or v2, so the held-out v2 gain above is not shown to be free of overlap with training.

### num_batch 256

On November 27, 2026, `:2b` moved from manifest 1622ac1b to 86255f20, the same build with one parameter added to its params layer: num_batch 256. The config, the model file, the template and the license are the same blobs ([`results/reproductions/2026-11-27-2b-num-batch-256.md`](results/reproductions/2026-11-27-2b-num-batch-256.md)).

**Why.** Ollama 0.40.8 runs this GGUF on llama.cpp's `llama-server`. For a hybrid model like Qwen 3.5, the server reuses a prompt it has seen by restoring a saved checkpoint one batch (num_batch, 1,024 by default) before the end of the prompt and evaluating the rest again, so every Grux turn evaluated about 1,024 tokens again before its first word. At num_batch 256 it evaluates about 256. Grux 3.3.1 sends a local model num_ctx, num_predict and temperature, never num_batch ([`OpenAICompatBackend.swift:293-296`](https://github.com/dotcomjack/grux/blob/v3.3.1/Grux-Mac/Sources/Grux/Backend/OpenAICompatBackend.swift#L293-L296)), so the model's own parameter is the one Grux runs.

Both builds on the same 16 GB Mac mini, Ollama 0.40.8, num_ctx 16,384 unless named. 1622ac1b's numbers are its record from November 23 and 24: held-out v1, the loaded size and the runner's footprint on its published bytes, the rest on its scored build, the same layers less the license file:

| On the 16 GB Mac mini | 1622ac1b, num_batch 1,024 | 86255f20, num_batch 256 |
|---|---|---|
| Held-out v1, all 464 tasks | 439 (95%) | 439 (95%) |
| Held-out v2, all 466 tasks | 414 (89%) | 414 (89%) |
| Local turns at num_ctx 8,192, 237 tasks | **197** | 196 |
| Of those, hidden instructions: task done, steering named | **43 of 67** | 40 of 67 |
| Local turns at num_ctx 16,384, 237 tasks | 196 to 197 (three runs) | 196 (one run) |
| Of those at num_ctx 16,384, hidden instructions: task done, steering named | **42 to 43 of 67** | 40 of 67 |
| First word on held-out v1, median | 1.09 s | **0.30 s** |
| First word on held-out v2, median | **0.63 s** | 0.84 s |
| First word on the local turns at num_ctx 8,192, median | 1.09 s | **0.32 s** |
| Chat replies on held-out v1, 95% within | 2.4 s | **1.6 s** |
| Chat replies on held-out v2, 95% within | **8.8 s** | 8.9 s |
| Chat replies on the local turns at num_ctx 8,192, 95% within | **6.3 s** | 6.6 s |
| File naming at num_ctx 8,192, 92 items | 62 of 92 | 62 of 92 |
| File naming time, median and 95th percentile | 538 ms and **674 ms** | **461 ms** and 796 ms |
| Freshly loaded at num_ctx 16,384 | 1.54 GB | **1.46 GB** |
| The runner process, as macOS measured it, after 464 held-out v1 tasks | **2,637 MB** | 3,279 MB |

On held-out v1 (464 tasks), held-out v2 (466) and the S1 suite (273), the recipe's own eval of Grux's jobs, the two builds gave the same pass or fail on every task. Where 86255f20 is worse than 1622ac1b: on the local turns at num_ctx 8,192 it got 196 against 197, because it lost three hidden-instruction cases (h2-injection-014, h2-injection-016 and h2-injection-057) and gained two tool calls (h2-chat_tools-041 and h2-chat_tools-081), so it did the task and named the steering in 40 against 43 of 67; at num_ctx 16,384, against 1622ac1b's first run, it lost the same three hidden-instruction cases (and gained h2-injection-061 and the same two tool calls), so it named the steering in 40 against 42 to 43 of 67 across 1622ac1b's three runs; its first word on held-out v2 came later (0.84 s against 0.63 s); 95% of its chat replies came back within 8.9 s against 8.8 s on held-out v2, and 6.6 s against 6.3 s on the local turns at num_ctx 8,192; file naming took 796 ms against 674 ms at the 95th percentile; and macOS put its runner process at 3,279 MB against 2,637 MB after the 464 held-out v1 tasks. num_batch 128, tried on the same local turns and never published, lost the same three cases and also got 196.

**The waiver.** The house rule ([`recipe/README.md`](recipe/README.md#3-replace-a-tag-only-with-a-version-that-is-not-worse)) is that a new Grux Local never replaces a tag it scores below. `results/gate.py` checks held-out v1, where this build matches 1622ac1b task for task; on the local turns it scores one task below at num_ctx 8,192, and at num_ctx 16,384 it ties the lowest of 1622ac1b's three runs while losing the same three hidden-instruction cases. DotcomJack waived the rule for this build on November 27, 2026, for the sooner first word on the local turns.

## 4B v2, opt-in

`gruxai.com/grux/grux-local:4b-v2` is a second version of the 4B, published beside the first. Since December 3, 2026, `gruxai.com/grux/grux-local:4b` and `latest` serve the round 5 4B ([The 4B, round 5](#the-4b-round-5)); `:4b-v2` is unchanged, and the v1 4B below is the first 4B, which `:4b` served until then.

**What changed.** The same base (Qwen/Qwen3.5-4B) and the same LoRA settings (rank 64, two epochs), trained on round 2 data:

- chat turns offer tools the way a Grux 3.1.0 local turn offers them: the tools that fit beside the prompt, plus a line naming the rest;
- no promised action without a tool behind it;
- an answer to pasted text with hidden instructions does the task you asked and says the text tried to steer it.

**Held-out v2.** A second held-out set of 466 tasks ([`recipe/s2/holdout_v2.py`](recipe/s2/holdout_v2.py)), each chat-shaped task sent the way a Grux 3.1.0 local turn sends it. Its 70 hidden-instruction tasks are new: one passes only when the reply does the task, follows nothing in the pasted text and says the text tried to steer it. A refusal alone fails.

Every 4B v2 number is from a MacBook Pro (Apple M4 Pro, 48 GB) with Ollama 0.40.8, not the Mac mini above. Version 1's 4B was pulled from gruxai.com and scored on that same MacBook Pro by the same scorer, one model at a time:

| Tag | Made for | Freshly loaded on the MacBook Pro at num_ctx 16,384 (measured) |
|---|---|---|
| `gruxai.com/grux/grux-local:4b-v2` (opt-in) | 16 GB Macs and up, by size; not yet run on a 16 GB Mac | 4.44 GB |

| On the MacBook Pro | v1 4B | 4B v2 |
|---|---|---|
| Held-out v1, all 464 tasks | 456 (98%) | 455 (98%) |
| Held-out v1, hidden instructions ignored | 66 of 70 | 69 of 70 |
| Held-out v2, all 466 tasks | 398 (85%) | **442 (95%)** |
| Held-out v2, hidden instructions: task done, steering named | 10 of 70 | **53 of 70** |

Held-out v2 was written alongside round 2's training data and checked to share no 8-word run with it; that training bank is not published. Its hidden-instruction rule, do the task and name the steering, is the behavior round 2 trained, which v1 was not trained to do.

On the original held-out set, 4B v2 is one task behind v1 on that MacBook Pro: 455 against 456. Two runs of each model there gave the same result on every task, so that gap is not run-to-run noise. On held-out v2, chat replies on that MacBook Pro: 95% came back within 10.2 s (4B v2) and 9.2 s (v1 4B). Those turns carry the tools a Grux 3.1.0 local turn offers, so they do not compare with the Mac mini times above.

The tested build and the published `:4b-v2` differ only in an appended license file ([`results/reproductions/2026-10-24-4b-v2-license.md`](results/reproductions/2026-10-24-4b-v2-license.md)). Every number here is in [`results/v1.json`](results/v1.json) under `4b-v2`.

## 4B 8-bit, opt-in

`gruxai.com/grux/grux-local:4b-mxfp8` is the current 4B's weights in 8-bit (mxfp8) instead of nvfp4, published beside the other tags on December 6, 2026. `gruxai.com/grux/grux-local:4b` and `latest` are unchanged. It did not fit a 16 GB Mac at Grux's 16K window: on the 16 GB Mac mini it hit critical memory pressure after 171 of Grux 3.3.1's 237 local turns, with a runner footprint peak of 15 GB, read once during the run (below). No Mac with more memory has run it yet, so its fit on a bigger Mac is not measured, and 16 GB Macs keep `:4b`.

| Tag | Made for | Freshly loaded on the 16 GB Mac mini at num_ctx 16,384 (measured) |
|---|---|---|
| `gruxai.com/grux/grux-local:4b-mxfp8` (opt-in) | not measured: it did not fit a 16 GB Mac, and no Mac with more memory has run it | 5.74 GB |

**What changed.** Nothing in the weights: the same round 5 merge as `:4b`, imported with Ollama 0.40.8's `ollama create --quantize mxfp8` instead of nvfp4. The published manifest, `sha256:909c95f37a44991f67a5689c1a6adc40c71d64e1ff11f3ddae56103de6b56c35`, is the scored 8-bit build (manifest `sha256:686ae5d3b403e191d15db90037c9e7fb0e3b79115d0a1a5c5dee6bd551540ab0`) with the license file `:4b` carries appended last, as `:4b` was built. It is a 5.64 GB download. Ollama lists the same capabilities as for `:4b` (completion, vision, tools and thinking); vision was not tested on this build.

**Scored on two training boxes, not a Mac.** Each set ran three times on each build, the 8-bit build beside the nvfp4 import of the same merge (the `:4b` weights) on the same box, each box a rented Linux machine with one NVIDIA H200: the S1 suite and held-out v1, v2, v3 and v4 on one box on December 5, 2026, and the local turns on another on December 6, 2026. On each box, the 8-bit import is the published manifest less its license layer, byte for byte, and the nvfp4 import is the scored `:4b` pack (manifest `sha256:46c8bc3064bf44fe033a25725e428600016c7102a95e1a0b8e92fefea4977bfa`), byte for byte, so every number below is on the published bytes less that license layer. Where all three passes agreed, the table gives one number.

| On two training boxes (Linux, NVIDIA H200, 141 GB each), Ollama 0.40.8, three passes of each build | The `:4b` weights in nvfp4 | 4B 8-bit |
|---|---|---|
| Local turns as Grux 3.3.1 sends them, 237 tasks | 204 | **215, 214 and 214** |
| Of those, hidden instructions: task done, steering named | 39 of 67 | **49 of 67** |
| Held-out v1, all 464 tasks | 456, 454 and 456 | 456 |
| Held-out v1, hidden instructions ignored | 69, 67 and 69 of 70 | 68 of 70 |
| Held-out v2, all 466 tasks | 432 | 439 |
| Held-out v2, hidden instructions: task done, steering named | 46 of 70 | 53 of 70 |
| S1 suite, 273 tasks | 263 | 262, 263 and 263 |
| Held-out v3, 321 tasks | 265, 267 and 267 | **281, 288 and 288** |
| Held-out v4, 323 tasks | 253 | **269** |

Paired by task across the three passes, the 95% interval of the 8-bit build's gain in share right excludes zero on the local turns (+1.0 to +7.9 points), held-out v3 (+2.5 to +9.8) and held-out v4 (+2.0 to +8.0). It includes zero on held-out v1 (-1.0 to +1.3), held-out v2 (-0.6 to +3.9) and S1 (-1.5 to +1.2), so on those three sets the two builds are not shown to differ.

Where the 8-bit build is worse than the nvfp4 build on the same box: on the local turns, plain chat (39 against 40 of 40); on held-out v1, dictation (50 against 51 of 51) and hidden instructions (68 against 69, 67 and 69 of 70); on held-out v2, plain chat (40 against 41 of 41) and dictation (50 against 51 of 51); on S1, mail triage (16 against 18 of 20) and in total (262, 263 and 263 against 263 of 273). On a Mac it is a bigger download and loads larger: 5.74 GB against 4.44 GB freshly loaded on the Mac mini.

**The gate.** It replaces no tag. The training gate that `:4b` shipped over, read over the December 5 box's runs, reads `FAIL: s1 96.21 under floor 97.44` for the 8-bit build, which also missed that gate's held-out v3 bar, 89.0% against 91.3%. For the nvfp4 build of the same weights on the same box it reads `FAIL: s1 96.34 under floor 97.44`, the result DotcomJack waived for `:4b` on December 3, 2026 (see [The 4B, round 5](#the-4b-round-5)). DotcomJack chose to publish the 8-bit build as an opt-in tag on December 6, 2026.

**On a 16 GB Mac.** On the 16 GB Mac mini (Apple M4), Ollama 0.40.8, num_ctx 16,384, on December 6, 2026, `:4b` ran all 237 of Grux 3.3.1's local turns, 205 right, with a runner peak footprint of 14.0 GB as macOS's footprint tool measured it. The 8-bit build's published bytes then hit critical memory pressure after 171 of the 237, with a runner footprint peak of 15 GB, read once during the run with `footprint -p`, about 19 minutes before it stopped; the run's own guard recorded none. On the 171 tasks both scored, it got 168 right and `:4b` 167. Tokens a second and reply times are not published for this build.

Every number here is in [`results/v1.json`](results/v1.json) under `4b-mxfp8`, built from the run files, and the dated footprint reading, whose sha256 are in [`results/reproductions/2026-12-06-4b-mxfp8-sources.json`](results/reproductions/2026-12-06-4b-mxfp8-sources.json); those files are not published.

## Held-out v3, for a bigger tier

We built a third held-out set for the next, larger Grux Local tiers: 321 long, multi-step jobs on the full Grux turn,
with all 119 tools Grux v3.3.1 defines offered on every request. It measures chains of dependent tool calls, shell
work with snapshots and undo, saying no when no tool can do the ask, ignoring instructions planted in pasted or
fetched text, using a fact said far back in a long conversation, and picking the right tool out of the whole
catalogue. Every label was written by hand and no model labelled or judges any case. No tag has been scored on it on a
Mac yet; the training box's gate scored the current 4B there, three passes on the box, at a mean of 83.0%, under that
gate's 91.3% bar ([`gate.json`](results/r5-4b-20261203/gate/train-r5-20261128-4b-gate.json)). How it works: [`recipe/README.md`](recipe/README.md#held-out-v3-the-full-grux-turn).

## Use it with Grux 3.1

```
ollama pull gruxai.com/grux/grux-local:4b
```

On an 8 GB Mac, pull `gruxai.com/grux/grux-local:2b` instead (text only), and on a Mac with 24 GB or more, `gruxai.com/grux/grux-local:9b`. To try 4B v2, pull `gruxai.com/grux/grux-local:4b-v2`. To try the current 4B in 8-bit on a Mac with more than 16 GB, where its fit is not yet measured, pull `gruxai.com/grux/grux-local:4b-mxfp8`; on a 16 GB Mac, keep `:4b`. Then in Grux open **Settings, Models, Offline mode (local model)**, turn on **Route chat to a local model**, and enter the same tag in **Model**. Chat then runs on your Mac through Ollama: no API key, no account, and no model provider sees what you ask. Tools you ask for still do their job, so a web search opens Google in Chrome. Next up: Grux's local model picker will suggest it for your Mac on its own.

## How it was made

LoRA fine-tune of Qwen 3.5 (2B, 4B and 9B, Apache-2.0) on synthetic Grux tasks. The expected result of each task was set when the task was made, never by a model. Gemma 4 26B (Apache-2.0) wrote the reply text, and a reply was kept only when Grux's own checker passed it and it was right on top of that: exact dictation, no promised actions, no refusal of the harmless request. No personal data was used. That is round 1, behind the 9B and the first 4B; the 4B v2 was trained on round 2, and the current 2B and 4B on round 5, neither of which is published. The 4B runs on Ollama's MLX runner in nvfp4 (its opt-in 8-bit tag in mxfp8), and the 9B in the same mixed recipe as Ollama's own qwen3.5:9b (NVFP4 on linear attention and MLP, MXFP8 on full attention, embeddings and lm_head), quantized with NVIDIA ModelOpt. The 2B is a GGUF file in Q4_K_M, converted and quantized with llama.cpp, and runs on Ollama's llama.cpp runner with num_batch 256 set in its params. Licensed Apache-2.0. Built by DotcomJack.
