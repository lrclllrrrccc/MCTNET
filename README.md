# MTCANet

A multi-scale temporal clinical risk prediction model based on structured UMLS concepts, ClinicalBERT representations, hierarchical contrastive learning, Gramian alignment, and Transformer-based feature fusion.

![MTCANet model architecture](assets/model_architecture.png)

# Dependencies

- Python 3
- TensorFlow
- NumPy
- SciPy
- scikit-learn
- python-dateutil
- absl-py

Optional dependencies:

| Dependency | Purpose |
|---|---|
| tqdm | Console progress logging |
| tabulate | Tabular evaluation output |

# Installation

Install the required Python dependencies:

```bash
pip install tensorflow numpy scipy scikit-learn python-dateutil absl-py tqdm tabulate
```

## Usage

```bash
python run_experiment.py --data_dir DATA_DIR --output_dir OUTPUT_DIR [flags]
```

### Required flags

```text
--data_dir
    Directory containing the HAA training, development, and testing cohorts.

--output_dir
    Directory used to save checkpoints, predictions, and evaluation summaries.
```

## Training and Evaluating HAA

Run the following command from the MTCANet project root. Set `DATA_DIR` to the
HAA input directory and `OUTPUT_DIR` to the directory where experiment outputs
should be written:

```bash
export DATA_DIR=/path/to/inputs
export OUTPUT_DIR=/path/to/output/directory

python run_experiment.py \
  --data_dir="$DATA_DIR" \
  --output_dir="$OUTPUT_DIR" \
  --do_train \
  --do_test \
  --do_predict \
  --print_performance \
  --save_tabbed_results \
  --time_repr both \
  --delta_enc sinusoid \
  --delta_combine add \
  --augment_negatives 0 \
  --dropout 0.3 \
  --observational_dropout 0.3 \
  --correct_imbalance weighted \
  --num_epochs 10 \
  --min_pred_window 24 \
  --max_pred_window 96 \
  --snapshot_encoder DENSE \
  --multiscale_windows 1 \
  --multiscale_windows 3 \
  --multiscale_windows 7 \
  --multiscale_projection \
  --use_transformer \
  --transformer_num_layers 1 \
  --transformer_num_heads 2 \
  --transformer_dff 512 \
  --use_contrastive \
  --use_gram_loss \
  --use_hierarchical_contrastive \
  --use_clinical_text \
  --clinicalbert_csv="$DATA_DIR/clinicalbert_768_allnotes_cutoff.csv" \
  --clinicalbert_dim 768 \
  --strict_clinical_text \
  --clear_prev
```

The command trains the HAA model with:

- DENSE snapshot encoding;
- 1-day, 3-day, and 7-day multi-scale windows;
- multi-scale feature projection;
- a one-layer, two-head Transformer with a 512-dimensional feed-forward network;
- bidirectional hierarchical contrastive learning;
- Gramian alignment;
- ClinicalBERT features with a dimension of 768;
- weighted class-imbalance correction;
- 10 training epochs and a 24-to-96-hour prediction window.

## Data Format

The HAA data directory should contain the following files:

```text
$DATA_DIR/
├── train.chronologies.csv
├── train.admittimes.csv
├── train.labels.csv
├── devel.chronologies.csv
├── devel.admittimes.csv
├── devel.labels.csv
├── test.chronologies.csv
├── test.admittimes.csv
├── test.labels.csv
└── clinicalbert_768_allnotes_cutoff.csv
```

### Chronology CSV format

Chronology files use the following header:

```text
subject_id,hadm_id,timestamp,observations
```

`observations` is a space-separated sequence of structured clinical concept identifiers, such as UMLS CUIs.

### Admission CSV format

Admission files use the following header:

```text
subject_id,hadm_id,timestamp
```

### Label CSV format

Label files use the following header:

```text
subject_id,hadm_id,timestamp,label
```

`label` is a binary value indicating the target clinical outcome.

### ClinicalBERT feature format

The ClinicalBERT feature file is indexed by `subject_id` and `hadm_id`, followed by a 768-dimensional clinical text representation.

## Output

Training checkpoints, prediction files, TensorBoard summaries, and tab-separated evaluation files are written to the configured output directory:

```text
$OUTPUT_DIR
```

## License

This project is intended for research and academic use.
