# GeneEm-CLIP

Biological Knowledge-Enriched CLIP Embeddings for Inductive Gene–Gene Interaction Prediction.

## Research data

Download the archived data and experimental outputs from [Zenodo](https://doi.org/10.5281/zenodo.24918785). Extract the relevant folders into the repository root, preserving their original names. The deposit contents have not been independently verified here.

## Installation

Use a clean Python environment (Python 3.10 or 3.11 is a suggested starting point). Run `pip install -r requirements.txt`. The dependency list is inferred from the scripts, not a historical environment lockfile. TensorFlow uses its v1 compatibility API. GPU support is optional but recommended for CLIP training.

## Reproduction

Run commands from the repository root. The original Colab workflow is retained under `notebooks/` for provenance; it contains Google Drive paths and notebook shell syntax and is not a standalone Python program. In Colab, adapt its paths to your extracted data and repository. Do not overwrite archived outputs; use a separate working copy. The notebook includes annotation retrieval, biological CLIP encoding, GenePT preparation, common split construction, multi-seed evaluation and figure generation. For exact historical inputs, use archived annotations and embeddings rather than querying live services again.

Example frozen baseline:

```bash
python src/create_pretrained_clip_embeddings.py --data-dir predictionData --output-dir pretrained_clip_seed42 --batch-size 64 --seed 42
python src/GGIPNN_Classification_corrected.py --data-dir predictionData --embedding-pt pretrained_clip_seed42/embeddings/gene_embeddings_200d.pt --output-dir pretrained_clip_ggipnn_seed42 --epochs 10 --batch-size 128 --seed 42
```

Final controlled comparison using archived embeddings (shell example):

```bash
for seed in 42 123 2026; do
  python src/GGIPNN_Classification_corrected.py --data-dir predictionData_genept_common --embedding-pt biological_clip_seed42/embeddings/gene_embeddings_200d.pt --output-dir multiseed_results/Biological_CLIP/seed_$seed --epochs 30 --batch-size 128 --seed $seed
  python src/GGIPNN_Classification_corrected.py --data-dir predictionData_genept_common --embedding-pt genept_seed42/embeddings/gene_embeddings_200d.pt --output-dir multiseed_results/GenePT/seed_$seed --epochs 30 --batch-size 128 --seed $seed
done
```

The original exploratory experiments use the original split; the final comparison uses the common GenePT-covered split. Classifier checkpoints are selected by validation average precision. Training rows with conflicting pair labels are removed at runtime. Only load trusted PyTorch and joblib files.

## Figures

The plotting script reads `paper_results/all_experiment_results.csv`. Original filename mapping: `Figure3_Residual_Adapter` = manuscript Figure 1; `Figure2_CLIP_Configurations` = Figure 2; `Figure4_Final_Comparison` = Figure 3. Run `python scripts/plot_results.py` from the repository root after extracting the data.

## Attribution and limitations

The GGIPNN architecture is inherited from the original benchmark implementation; retain its upstream attribution and confirm redistribution permissions before publishing. GenePT source: https://zenodo.org/records/10833191. CLIP: https://huggingface.co/openai/clip-vit-base-patch32. Biological annotations: https://mygene.info/.

The five experimental scripts and GGIPNN module are preserved unchanged. Syntax checks are not full reproduction tests. Historical package versions, dataset contents and upstream licensing require author verification. No new license has been assigned pending author approval.
