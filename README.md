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



## Can my model be saved?

One number decides: **c = moved weights / unknowns**. Moved weights are the ones that differ between the merged file and the original. An m × n matrix with a LoRA of rank r has r(m + n − r) unknowns. For ordinary changes and floating-point formats, the best possible error e follows

$$e\,(\ln(1/e)+1.594)=0.883/c .$$

There's no fitted number in it, and nothing about the model or the computer. It's derived in the [paper](paper/rounded-away.pdf). One step of the derivation is heuristic, so we tested it. Below about half a moved weight per unknown, almost nothing comes back. `python restore.py law` prints the table.

## Results

**Part of the exam is still running** (99 of 160 authors read). The marks were fixed beforehand ([exam/MARKS.md](exam/MARKS.md)), and misses will stay in.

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
- In merged files that other people published (36 checked pairs so far), the same held for 43 of 43 matrices.

"Wrong by" means the size of the error divided by the size of the true change. The true change was only used to measure it.

## What was known before

Three projects published the same basic idea in December 2026, days before us, and we didn't know them when we built this: [lora-archaeology](https://github.com/tcjj3/lora-archaeology), [residual](https://github.com/janaSunrise/residual) and [unmerge](https://github.com/abishek-ctrl/unmerge). All three fit a low-rank change into the rounding intervals. If you need a tool, look at theirs too. What we add:

- a law that says beforehand how much can come back, and when nothing will,
- a self-check, so that you don't have to trust the answer,
- theorems about how much every stored number contributes and what no method can beat,
- an exam with many public adapters and marks fixed beforehand.

That gentle training vanishes in bf16 was reported by [Gao and Gao, 2026](https://arxiv.org/abs/2610.41073) and others. To avoid the loss in the first place, see [fair-merge](https://github.com/edgaruribe369/fair-merge).

## What it can't do

- It needs the exact original, in the same format as the merged file.
- It's made for merges with ordinary rounding. Files that were rounded at random are a different puzzle.
- Low-rank changes only. After full fine-tuning there are as many unknowns as numbers.
- Near c = 1 it can get stuck with part of the answer. The self-check shows it.
- It takes seconds to minutes per matrix on a processor.

## Files

| | |
|---|---|
| `restore.py` | the tool |
| `tests/test_restore.py` | a small test without a download |
| `paper/rounded-away.pdf` | draft of the paper: the law, the theorems, the exam |
| `exam/` | the marks we set beforehand and the results |

## Who made this

Edgar Uribe, independent researcher. **Nobody outside has reviewed this yet**, so please try to break it, and open an issue when you do.

## License

Programs: [Apache License 2.0](LICENSE). Texts, figures, papers and result files: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

In short: use it, change it and build on it, also commercially. Just keep the name and a link to this page.
