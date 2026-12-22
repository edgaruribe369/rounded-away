# Result of the exam

Graded on December 22, 2026. All six marks were reached.
| Mark | Asked for | Found | Grade |
|---|---|---|---|
| W1 (main) | 90% of group A with c >= 2 wrong by at most 20% | 71 of 71 | passed |
| W2 | 90% within 0.5 to 1.5 times the law, c 1.5 to 20 | 51 of 51 (middle 0.81, range 0.52 to 1.15) | passed |
| W3 | self-check within 5 points in 90%, no false good news | 236 of 236, 0 of 264 | passed |
| W4 | closer than matrix completion in 80%, middle ratio at most 0.9 | 26 of 27, middle ratio 0.80; closer than the best low-rank cut in 27 of 27 | passed |
| W5 (main, real files) | 40 verified pairs, 90% wrong by at most 20% | 61 pairs, 77 of 77 matrices from 33 authors | passed |
| W6 | worse than the merged file in at most 1% | 0 of 254 | passed |

Notes, all of them needed next to the grades:
- One crash. The rival (matrix completion) stopped in one matrix, because torch's decomposition routine didn't converge. Fixed at 12:13 without touching the method: the same decomposition with another LAPACK routine, and a setting that runs away keeps its last good round.
- 99 of the 160 authors gave no verified pair. 67 pairs of files failed only because their config stores the number of layers under another name, 25 because the merged file isn't what a plain bf16 merge would give, the rest weren't public or had other names inside.
- Our gain over completion is bigger with many clues (0.67 for c >= 4) than with few (0.92 below c = 2). We had expected the opposite.
- The law in this rule's text (0.293 ... / (c - 0.7)) was replaced afterward by e(ln(1/e) + 1.594) = 0.883/c, which has no fitted number. The mark W2 was graded with the formula of this rule. Both are in the paper.
- Three projects on GitHub published the same basic idea this month (tcjj3/lora-archaeology, janaSunrise/residual, abishek-ctrl/unmerge). Where little had been swallowed, unmerge's published errors are smaller than ours in 24 of 24 matrices. Where much had been swallowed, ours are smaller in 12 of 12.
- Below c = 0.5, strong directions came back in 8 of 17 matrices, with errors of 45% to 92%. "Nothing comes back" would be wrong.
