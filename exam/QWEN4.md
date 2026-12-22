> Copied word for word from our lab log. There it was committed on December 22, 2026 at 12:52:20 Pacific time, before the program had seen any matrix of Qwen4. File names and rule numbers in the text belong to the lab. The result was added at 13:10.

# Rule 63: does swallowed training come back on Qwen4, too?
Written 22 December 2026, before the restoring program has seen any Qwen4 matrix (the commit has the exact time).

Question. In rule 51 the program calculated swallowed training back from nothing but the merged file and the public original: 71 of 71 matrices with c >= 2, on models that are up to two years old. Does it hold on the newest one, Qwen4-35B-A3B, without changing a line?

Files. All 47 public trainings of rule 61 that lose more than a tenth in an ordinary bf16 merge (every group, not only rewards). From each one two changed matrices, drawn with seed 63 among those with at least a million weights: 94 matrices, 25 authors, 63_list.json. We do the merge ourselves, as the usual tool does it (32 bits, then the nearest bf16 number). The program (revive.py of rule 51, unchanged) sees only the merged matrix and the original. The adapter is used afterward, to measure the error.
Known before: the share of moved weights of these matrices (rule 61), so c is known. In 41 of the 47 trainings the middle c is at least 2.

Error = |restored change - true change| / |true change|. c = moved weights / (r (m + n - r)). Law of rule 51: error e with e (ln(1/e) + 1.594) = 0.883 / c.

Marks, the same as in rule 51 where possible:
- **Y1 (main)**: matrices with c >= 2: wrong by at most 20% in at least 90% of them.
- Y2 (the law): c between 1.5 and 20: the error is 0.5 to 1.5 times the predicted one in at least 90%.
- Y3 (honesty of the program): self-check within 5 points of the truth in at least 90% of the matrices with c >= 1, and nowhere false good news (it says at most 25%, the truth is above 35%).

Guess: Y1 90%, Y2 80%, Y3 80%.
Not independent: some authors published several versions of one training (one of them has many). The report also counts authors.
What this rule doesn't show: whether the behavior comes back, and whether files that strangers merged can be restored. Rule 51 had 61 such pairs for older models.
Program: 63_newer_back.py. If it crashes, the crash is fixed without touching the method and noted here.

## Result (22 December 2026, 13:10)
**All three marks passed.** No crash, no change of the program.

| Mark | Asked for | Found | Grade | My guess |
|---|---|---|---|---|
| **Y1 (main)** | 90% of the matrices with c >= 2 wrong by at most 20% | **84 of 84**, the worst 13.8% | **passed** | 90% |
| **Y2 (law)** | 90% within 0.5 to 1.5 times the law, c 1.5 to 20 | **69 of 75** (92%), range 0.53 to 1.73 | **passed** | 80% |
| **Y3 (self-check)** | 90% within 5 points with c >= 1, no false good news | **91 of 91**, 0 | **passed** | 80% |

- Middle error of the 84: 72.2% in the merged file, 1.8% after restoring. All 25 authors have at least one matrix that came back.
- The errors are 26% above the law in the middle (rule 51: 19% below). They're small numbers: 1.5% instead of 1.1%. The six that miss Y2 are all above it. The reason isn't known. Maybe the program stops a little early on Qwen4's bigger matrices.
- Fewer than 2 clues per unknown (10 matrices): wrong by 14.6% to 72.7%, and the self-check says so every time.
- Two of the 47 trainings are the same one in two formats, so four of the 94 matrices are really two.
- What was needed: only the merged matrix and the public original, on the processor, 1 to 110 seconds per matrix. We did the merges ourselves.
