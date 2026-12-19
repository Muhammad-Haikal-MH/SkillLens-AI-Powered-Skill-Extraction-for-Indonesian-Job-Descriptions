# SkillLens — Indonesian Job Skill Extraction Using IndoBERT

**SkillLens** is an NLP-based application that automatically extracts and categorizes skills from Indonesian job descriptions using a fine-tuned IndoBERT Named Entity Recognition (NER) model.

### Project Objectives
- Identify skill requirements from unstructured job descriptions.
- Classify entities into **Hard Skills, Soft Skills, and Technologies**.
- Provide structured, interpretable results to support job requirement analysis.

### Dataset
- **Source:** NERSkill.Id
- **Original:** 4,301 sequences
- **After cleaning:** 3,867 sequences
- **NER labels:** 7 BIO tags (`O`, `B/I-HSkill`, `B/I-SSkill`, `B/I-Tech`)

### Methodology
Data Cleaning → Group-Aware Splitting → Selective Chunking → WordPiece Tokenization → BIO Label Alignment → IndoBERT Fine-Tuning → Entity-Level Evaluation

### Model Performance (Validation Set)

| Model | Precision | Recall | F1 |
|---|---:|---:|---:|
| IndoBERT Baseline | 76.47% | 76.98% | 76.72% |
| IndoBERT + Label Smoothing | 75.87% | 77.97% | 76.91% |

*Results are from validation data. Final test-set evaluation is pending.*

**Model:** `indobenchmark/indobert-base-p1`

**Task:** Token Classification / Named Entity Recognition
