> Copied word for word from our lab log. There it was committed on December 22, 2026 at 09:27:56 Pacific time, before the program had seen any file of the exam. File names in the text belong to the lab. The law on the front page was found after that. The marks use an older, simpler formula.

# Rule 51: bringing swallowed training back
Written 22 December 2026, 09:20, before any matrix of group A was given to the program and before any file of group B was opened.

Question. A merged file x = round(g + L) is public, and so is the original g. L is the low-rank patch of a fine-tune. Most of its changes were rounded away (rule 50). Can the whole patch be brought back from x and g alone?
Idea. Every stored number is an exact statement: L lies between the two edges of its rounding cell. Small weights have small cells and say a lot. The program (revive.py) looks for a low-rank patch that fits all statements. It hides 5% of the clues from itself and uses them at the end to say how wrong it is. It doesn't get the number of directions or anything else from the adapter.
The law. c = moved weights / unknowns, unknowns = r(m+n-r) for an m x n matrix and a patch with r directions. Predicted error: 0.293 * sqrt(m^2+n^2)/(m+n) / (c - 0.7). The 0.293 comes from theory (normal patch, steps spread evenly near zero), the 0.7 was fitted on practice. Nothing in it depends on the model, the number format or the computer.

Practice (all seen before): five adapters of Qwen3-4B, made ten times quieter: 15 matrices, for c >= 1.4 wrong by 9 to 24%, the law within a factor 0.76 to 0.96, self-check within 2 points. One matrix with c = 1.25 got stuck at 62%, and the self-check said so. Made-up matrices with 5, 8 and 11 bits: ratio to the law 0.59 to 1.01 for c from 1.6 to 20. Below c = 1 mostly nothing comes back.

Files. **Group A**: the 33 adapters of rule 50 (group R) that keep less than 90%, three matrices each as far as they are changed. For these the shares of moved and kept weights are known from rule 50, restoring hasn't been tried with any of them. We do the merge ourselves, exactly as the usual tool does (checked). **Group B**: merged files as strangers published them, revive_list_B.json, the first 160 authors in random order, up to three pairs per author, the first pair that holds what its name says counts. The adapter is used for two things only: to check that merged = round(original + patch) (at most 5% of the changes may differ), and afterwards to measure the error. Only names, tags and dates were seen. Files that fail this check are listed with the reason.
Error = |restored patch - true patch| / |true patch|. Back = share of the patch along the true one, as in rule 50.

Marks:
- **W1 (main)**: group A, matrices with c >= 2: wrong by at most 20% in at least 90% of them.
- W2 (the law): group A, c between 1.5 and 20: the error is 0.5 to 1.5 times the predicted one in at least 90%.
- W3 (honesty of the program): self-check within 5 points of the truth in at least 90% of all matrices of A and B with c >= 1, and nowhere false good news (it says at most 25%, the truth is above 35%).
- W4 (against the strongest known tool): better than matrix completion in at least 80% of the matrices of A with c between 1 and 8, and the middle ratio of the errors is at most 0.9. The rival gets the true number of directions and the best of three settings, chosen with the answer key. (Matrices up to 24 million weights and 64 directions.)
- **W5 (main, real files)**: group B, at least 40 verified pairs, and of the matrices that keep less than 90% and have c >= 2, at least 90% are wrong by at most 20%.
- W6 (no harm): where the program doesn't warn (self-check below 90%), the restored patch is more than 1 point worse than the merged file itself in at most 1% of the matrices of A and B.
Reported without a mark: everything below c = 2, and how many published files don't hold what their names say.
Guess: W1 90%, W2 75%, W3 70%, W4 75%, W5 65%, W6 85%.

What this rule doesn't show: whether the behavior comes back too. That is the next rule.
Programs, frozen with this rule: 51_revive.py, 51_revive_net.py, 51_revive_rivals.py, 51_revive_law.py, 51_list_B.json, 51_revive_list_B.py. If a program crashes, the crash is fixed without touching the method and noted here.
A dry run on four pairs of authors that this lab had opened before (steven0226, Cyrax321, mikan-research; they are in no list of this rule) showed that the program for group B works: five real matrices wrong by 0.5 to 2.6%, one file refused because it is stored in 4 bits.
