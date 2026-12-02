# single-cell-interp

How does an autoencoder represent the interferon response in single-cell RNA-seq
of PBMCs?

**Notebook:**
[nb.py](https://github.com/theairbend3r/single-cell-interp/blob/main/notebooks/nb.ipynb)

## Experiment and Analysis

### Goal

- Study how an autoencoder trained on single-cell gene expression represents the
  interferon response. Test whether a single latent direction can transform
  control cells into interferon-stimulated cells.

### Hypothesis

- Interferon stimulation is encoded as an approximately linear direction in the
  autoencoder's latent space. Adding this direction to the latent representation
  of a control cell should raise the expression of known interferon-stimulated
  genes (ISGs), while leaving other genes largely unchanged.

### Dataset

- The Kang dataset (Kang et al., 2018) contains single-cell RNA-seq profiles of
  peripheral blood mononuclear cells (PBMCs) from 8 lupus patients. Each
  patient's cells were either left untreated (control) or stimulated with
  interferon-beta.

### Results

- Check out the `./notebooks/` directory.
