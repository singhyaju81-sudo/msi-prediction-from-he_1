\# Predicting Microsatellite Instability (MSI) from H\&E Whole-Slide Images



\*\*Author:\*\* Yajuvinder (@singhyaju81)



Predicting microsatellite-instability status (MSI-high vs microsatellite-stable) directly from routine H\&E histology in colorectal cancer, using a pathology foundation-model encoder plus an attention-based multiple-instance-learning (MIL) classifier — and then using a histotechnologist's eye to confirm the model attends to the morphology a pathologist would expect.



!\[Method pipeline](figures/figure\_pipeline.png)



\## Plain-language summary



Microsatellite instability (MSI) is a molecular property of some tumours that matters clinically — MSI-high (MSI-H) colorectal cancers are eligible for immunotherapy and can flag inherited (Lynch) syndrome. It is normally measured with a molecular assay. This project asks a simpler question: can a model read MSI status straight from the ordinary stained tissue slide?



The answer here is yes, to a useful degree. On held-out patients the model reaches an AUROC of 0.856 (AUROC = area under the ROC curve; 1.0 is perfect, 0.5 is a coin-flip). More importantly, when we look at which parts of the slide the model paid attention to, it concentrates on the tissue patterns genuinely associated with MSI-H (poorly-differentiated, solid tumour) and on conventional gland-forming tumour for the stable (MSS) cases — confirmed by manual histotechnologist review.



\## Headline result



!\[Results](figures/figure\_results\_card.png)



| Metric | Value | Notes |

|---|---|---|

| AUROC | 0.856 (95% CI 0.805–0.903) | Out-of-fold, site-aware 5-fold cross-validation |

| AUPRC | 0.634 (95% CI 0.525–0.738) | Baseline (prevalence) = 0.155 |

| Sensitivity / Specificity | 0.716 / 0.860 | At threshold 0.5 (tunable for screening) |

| Cohort | 523 slides (81 MSI-H, 442 MSS) | TCGA colorectal (COAD + READ) |



\## Model comparison (ablation): does attention-MIL earn its complexity?



Attention-MIL was compared against a simple baseline (mean-pooling every patch fingerprint into one average vector, then logistic regression) on the same features and the same site-aware folds.



| Method | AUROC (95% CI) | AUPRC (95% CI) |

|---|---|---|

| Mean-pool + logistic regression | 0.766 (0.695–0.833) | 0.452 (0.352–0.579) |

| Attention-MIL | 0.856 (0.805–0.903) | 0.634 (0.525–0.738) |



Attention-MIL wins by +0.090 AUROC; a paired bootstrap puts the 95% CI of that difference at 0.045–0.136 (excludes zero, so significant). Intuition: mean-pooling averages a focal diagnostic signal into a sea of normal tissue, while attention concentrates on the informative regions. Attention-MIL also uniquely yields the attention maps below.



\## Interpretability



!\[Attention interpretability](figures/figure\_attention\_composite.png)



The model is given only one label per slide — it is never told where the informative tissue is; the attention mechanism learns that on its own. For confident correct predictions: MSI-H high-attention regions are poorly-differentiated/solid tumour; the ignored regions on the same slide are muscle, stroma and fat; MSS high-attention regions are conventional gland-forming adenocarcinoma; and whole-slide attention concentrates in a focal tumour band. All panels were reviewed by a histotechnologist and judged consistent with known MSI-H / MSS morphology.



\## Methods



\- \*\*Data:\*\* TCGA colorectal (COAD + READ), diagnostic FFPE whole-slide images (public via the NCI Genomic Data Commons).

\- \*\*Labels:\*\* derived from the MANTIS score (≥ 0.4 = MSI-H); 96% concordant with an independent caller (MSIsensor ≥ 10). MSI-low pooled with MSS. Final: 523 slides, 81 MSI-H (15.5%).

\- \*\*Features:\*\* publicly released UNI2-h patch features (MahmoodLab) — 256×256 px tiles at 20×, 1536-dim per patch, with coordinates. A single-slide extraction dry-run demonstrates pipeline capability.

\- \*\*Model:\*\* gated-attention MIL head on frozen features; class-weighted loss (pos\_weight ≈ 5.4). Peak GPU memory \~0.2 GB (laptop RTX 4070, 8 GB).

\- \*\*Evaluation:\*\* site-aware 5-fold cross-validation grouped by TCGA Tissue Source Site (no site in both train and test), early stopping, pooled out-of-fold predictions with bootstrap CIs.



\## Per-fold consistency



| Fold | AUROC | Sites |

|---|---|---|

| 0 | 0.929 | 1 |

| 1 | 0.858 | 6 |

| 2 | 0.650 | 11 |

| 3 | 0.940 | 8 |

| 4 | 0.878 | 10 |



Four folds cluster 0.86–0.94; fold 2 (0.65) is a reported outlier that held the most source sites (stain/scanner heterogeneity is the leading hypothesis).



\## Limitations



Single cohort (TCGA colorectal); focal attention (whether the model needs only

