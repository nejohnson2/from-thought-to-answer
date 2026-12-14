# Status — From Thought to Answer (CoT Uncertainty Analysis)

**Last updated:** 2026-12-03
**Plan:** Post to arXiv, then submit to TMLR (no fees, rolling submission).

## Current State

- Data collected for two open-weight models (DeepSeek-R1-Distill-Llama-70B, Qwen3-32B) via vLLM on NVWulf, April 2026.
- **Decision (2026-12-03): no API-model collection for this paper.** o4-mini is retired and Gemini 2.5 Flash is deprecated. The paper is rescoped as a complete two-model raw-trace study, and the raw-vs-summarized comparison becomes a follow-up.
- Paper (`paper/neurips_2026/main.tex`) has been revised for prose, citations (bibliography errors fixed), related work (4 recent papers added), and expanded Methods 3.4/3.5. It compiles cleanly and an arXiv-style build (no BibTeX) passes.
- Verified: a fresh git clone plus `data/raw/*.jsonl` reproduces the pipeline end to end. Using the **April** version of `lexical_features.py` (commit `15d47c4`), all 390 result values match the paper exactly.

## To Do

### A. Blocking: results and code consistency
1. **Annotator mismatch.** The committed `src/annotate/lexical_features.py` (adds "maybe" patterns) changes 159 result values (e.g., Qwen3 suppression 84.4 → 84.6%, entropy r 0.203 → 0.216). Choose one:
   - Keep the new patterns, rerun `make annotate analyze visualize`, and update every number in the paper and tables (recommended), or
   - Revert the file to commit `15d47c4`.
2. **Back up `data/raw/`** (21 MB, irreplaceable GPU outputs; exists only on this laptop). Decide where the released dataset will live (Zenodo DOI or HF dataset), since the paper promises a release.
3. **Pin dependencies** in `requirements.txt` to the versions that reproduced the paper (Python 3.14.3, pandas 3.0.2, numpy 2.4.4, scipy 1.17.1, statsmodels 0.14.6, matplotlib 3.10.8, seaborn 0.13.2, pyarrow 23.0.1, tiktoken 0.12.0, datasets 4.8.4, scikit-learn 1.8.0). Reconcile with `environment.yml`, which says Python 3.11.

### B. Paper rescoping (from the API decision)
4. Rewrite the Limitations paragraph. Remove "data collection is ongoing" and the three API models, and frame the summarized-trace comparison as future work.
5. Remove remaining references to the "research design" and to RQ4 or transparency-regime comparisons. Keep the "raw trace regime" term only if it is still useful.
6. Remove the unused figures: `fig4_regime_comparison` has no data, and `fig2`/`fig5` aren't referenced. Alternatively, add fig5 (entropy correlation) to Section 4.5.

### C. Paper content gaps
7. **Answer correctness** isn't computed (`is_correct` not implemented). Either implement it for GSM8K/MATH/TriviaQA, or remove the mention of correctness/calibration models.
8. **"Validated against human labels"** (Introduction contributions) is unsupported. Either report agreement statistics (the plan was to hand-label 150 samples) or remove the claim.
9. **Semantic entropy sample count.** The code clusters 6 answers (the T=0 primary plus 5 at T=0.7), but the paper says 5. Fix the text (Sections 3.2, 3.4, 4.5) or the code.
10. **Attenuation** is defined in Section 3.3 but never reported. Report it or drop it.
11. **Qwen3-32B has no citation.** Add the Qwen3 technical report.
12. **"Suppression gradient steeper than confidence gradient"** was removed because Table 2 doesn't support it. If a different comparison was intended, restore it with the right metric.
13. Soften the Sharma et al. characterization ("RLHF creates incentives against honest expression of uncertainty") to an explicit extrapolation.
14. Reconsider Welch et al. (a vision-language, token-probability paper) as the counterpart to Yoon et al. Mei et al. 2025 is a closer text-only, verbalized-confidence match.
15. Consider adding Chen et al. 2025 ("Reasoning Models Don't Always Say What They Think") to the faithfulness discussion.

### D. Before posting
16. Author block: add an affiliation and confirm the NVIDIA email is the intended one (check whether an employer publication review is needed).
17. Optional: convert to the TMLR LaTeX template for the journal submission. arXiv can take the current format.
18. Rebuild the arXiv bundle (`main.tex`, `main.bbl`, `figures/fig1*.pdf`, `figures/fig3*.pdf`) after all edits, and strip `\emph{}` from the abstract for the arXiv form.

### E. Repo housekeeping (non-blocking)
- Explain or remove `data/raw/qwen3-32b.jsonl.bak` (larger than the live file).
- Remove empty `data/raw_payloads/` folders (API models and underscore duplicates).
- Add `.env.example`, and document that API keys are needed only for API collection.
- Stop tracking LaTeX build artifacts (`.aux`, `.blg`, `.out`), but keep `.bbl` for arXiv.
- The annotate step's console summary includes repeated samples (88% suppression), which is misleading next to the paper's 83.3% on primary samples only.
- Update README to reflect the two-model scope.

## Known Issues
- Model C is a **linear** mixed model (`smf.mixedlm`); the paper now says so. Coefficients are probability changes.
- The cluster scratch copy of the data has likely been purged.
