# rounded-away

**A fine-tune got lost when it was merged into a 16-bit file? Often it can be computed back from the merged file and the public original alone.**

When a LoRA is merged into a bf16 or fp16 model, every weight gets rounded. Gentle training (reward training, preference training, small learning rates) changes most weights by less than half a step, so most of the training vanishes. But it isn't gone. Every stored number still says between which two limits its change must have been, and a LoRA has far fewer unknowns than the matrix has numbers.

Three weights are enough to see it. Training changes them by b, 2b and 3b, and the format keeps three digits:

| original | true change | stored | visible change | what the stored number still tells us |
|---|---|---|---|---|
| 2.17 | b = 0.137 | 2.31 | 0.14 | b lies between 0.135 and 0.145 |
| 34.5 | 2b = 0.274 | 34.8 | 0.3 | b lies between 0.125 and 0.175 |
| 681 | 3b = 0.411 | 681 | **0** | b lies between −0.167 and 0.167 |

The biggest change has vanished from the file. Still we know from the first row that the third weight changed by about 0.42. A real matrix is the same puzzle with millions of numbers, and this program solves it.

## Use it

```
pip install numpy scipy torch safetensors huggingface_hub
python restore.py ORIGINAL MERGED OUT
```

`ORIGINAL` and `MERGED` are folders with safetensors files or names on the Hugging Face Hub. `OUT` gets an ordinary LoRA adapter (PEFT format) that holds the whole change, including the part that vanished. The program hides 5% of the numbers from itself and tells you how wrong it is on them. Matrices with too few clues are left out and listed.

### A real example

[NeelContractor/grpo-qwen2.5-0.5b-gsm8k](https://huggingface.co/NeelContractor/grpo-qwen2.5-0.5b-gsm8k) is a small reward-trained LoRA for Qwen2.5-0.5B-Instruct. We merged it into bf16 the ordinary way and gave the program nothing but the merged file and the public original.

| | carries this much of the change | wrong by | distance from the true fine-tune (KL per token) |
|---|---|---|---|
| merged file | 42.2% | 84.0% | 5.3e-5 |
| restored adapter | **99.5%** | **6.0%** | **2.4e-7** |

The program's own estimate was close: in the middle matrix it said 4.2%, and it was 4.6%. One of the 168 matrices had too few clues and was left out. One large matrix and 22 small ones (k_proj and v_proj) are wrong by 31% to 48%. The program flags them. It took 14 minutes with two processes on a busy laptop. The distance was measured in 32-bit arithmetic on 240 short texts of five kinds (documentation, program code, manual pages, Wikipedia, conversations). If both models are stored in 8 bits afterwards, the restored one is still 11% closer. In 4 bits, the coarse storage covers up the difference.

## Can my model be saved?

One number decides: **c = moved weights / unknowns**. Moved weights are the ones that differ between the merged file and the original. An m × n matrix with a LoRA of rank r has r(m + n − r) unknowns. While at most about a third of the weights have moved, the best possible error e in a floating-point format closely follows

$$e\,(\ln(1/e)+1.594)=0.883/c .$$

There's no fitted number in it, and nothing about the model or the computer. It's derived in the [paper](paper/rounded-away.pdf). One step of the derivation is heuristic, so we tested it. For bigger changes, where most weights have moved, results are usually better than this formula. Below about half a moved weight per unknown, almost nothing comes back. `python restore.py law` prints the table.

## Results

The exam is done, and all six marks were reached. They were fixed beforehand ([exam/MARKS.md](exam/MARKS.md)). Notes that belong next to them are in [exam/RESULT.md](exam/RESULT.md).

*Our own ordinary bf16 merges of 33 public adapters, 94 matrices (middle values):*

| moved weights per unknown (c) | matrices | the merged file is wrong by | after restoring, wrong by | the law says |
|---|---|---|---|---|
| below 0.5 | 11 | 99% | **100%** | 100% |
| 0.5 to 1 | 4 | 96% | **38%** | 51% |
| 1 to 2 | 8 | 97% | **26%** | 23% |
| 2 to 4 | 12 | 80% | **10%** | 7.4% |
| 4 to 8 | 17 | 75% | **3.8%** | 3.2% |
| 8 to 20 | 19 | 83% | **1.6%** | 1.5% |
| above 20 | 23 | 65% | **0.4%** | 0.4% |

- Up to c = 1, some matrices do better than the law. Their training mostly used a few strong directions (the program found 1 to 12 where the rank allows 16 or 32), and that's an easier puzzle than the rank says.
- Of the 71 matrices with c of at least 2, 71 came back with an error of at most 20%. The middle error is 2.0%, where the merged file itself is wrong by 73%.
- In merged files that other people published (61 checked pairs), the same held for 77 of 77 matrices with enough clues that had lost more than a tenth.
- The self-check was within 5 points of the truth in every matrix with c of at least 1, and it never gave false good news.
- Matrix completion, a standard method for such puzzles, was farther away in 26 of 27 matrices, although it got the rank and its best setting from the answer key.
- Compared with the published numbers of [unmerge](https://github.com/abishek-ctrl/unmerge) on its own test adapters, our error is smaller where much had been swallowed (12 of 12 matrices) and larger where almost nothing had been (24 of 24).

"Wrong by" means the size of the error divided by the size of the true change. The true change was only used to measure it.

### And on a brand-new model?

The adapters above belong to models that are up to two years old. So we fixed three more marks and ran the same program, without changing a line, on **Qwen4-35B-A3B** (December 2026, a mixture of experts). We took all 47 public adapters of it that lose more than a tenth in an ordinary bf16 merge, and two random matrices of each.

**All 84 matrices with c of at least 2 came back with an error of at most 20%.** The middle error is 1.8%, where the merged file itself is wrong by 72%. The 10 matrices with fewer clues stayed wrong by 15% to 73%, and the self-check said so each time. All three marks were reached ([exam/QWEN4.md](exam/QWEN4.md)).

## What was known before

Three projects published the same basic idea in December 2026: [residual](https://github.com/janaSunrise/residual) and [lora-archaeology](https://github.com/tcjj3/lora-archaeology) days before us, [unmerge](https://github.com/abishek-ctrl/unmerge) on the same day. We didn't know them when we built this. All three fit a low-rank change into the rounding intervals. If you need a tool, look at theirs too. What we add:

- a law that says beforehand how much can come back, and when nothing will,
- a self-check, so that you don't have to trust the answer,
- theorems for idealized cases about how much every stored number contributes and what no method can beat,
- an exam with many public adapters and marks fixed beforehand.

That gentle training vanishes in bf16 has been described since late 2025 and was measured several times in 2026, for example by [Gao and Gao](https://arxiv.org/abs/2610.41073). To avoid the loss in the first place, see [fair-merge](https://github.com/edgaruribe369/fair-merge).

## What it can't do

- It needs the exact original, in the same format as the merged file.
- It's made for merges with ordinary rounding. If a file was rounded at random, the answer is bad, and the self-check says so.
- Low-rank changes only. After full fine-tuning there are as many unknowns as numbers.
- It can get stuck with part of the answer, mostly near c = 1, but it also happened at c = 3.5 and 3.7. The self-check shows it.
- Without the adapter you don't know its true rank. The c in the report counts only the directions that were found, so it is too large if some are missing. Trust the self-check.
- It takes seconds to minutes per matrix on a processor.

## Before you publish a merged file

If the original is public, a merged file usually gives the adapter away too, even where rounding removed most of its effect. If your adapter has to stay private, keep the merged file private as well.

## Files

| | |
|---|---|
| `restore.py` | the tool |
| `tests/test_restore.py` | a small test without a download |
| `paper/rounded-away.pdf` | draft of the paper: the law, the theorems, the exam |
| `exam/` | the marks we set beforehand and the results |

## Who made this

Edgar Uribe, independent researcher. Part of [weight-lab](https://edgaruribe369.github.io/weight-lab/). **Nobody outside has reviewed this yet**, so please try to break it, and open an issue when you do.

## License

Programs: [Apache License 2.0](LICENSE). Texts, figures, papers and result files: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

In short: use it, change it and build on it, also commercially. Just keep the name and a link to this page.
