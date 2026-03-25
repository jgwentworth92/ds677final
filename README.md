# Academic Graph Link Prediction with MetaPath2Vec and GraphSAGE

A two-phase approach for link prediction on heterogeneous academic graphs using the AMiner dataset. Phase 1 learns node embeddings via MetaPath2Vec, and Phase 2 trains a GraphSAGE-based GNN for author-paper link prediction.

## Architecture

The pipeline consists of:

1. **MetaPath2Vec (Phase 1)** - Learns 128-dimensional node embeddings by performing random walks along the metapath: Author -> Paper -> Venue -> Paper -> Author
2. **GraphSAGE Link Predictor (Phase 2)** - Uses pretrained embeddings as input features for a heterogeneous GNN with specialized encoders per node type (Author, Paper, Venue) and an MLP edge decoder

### Graph Schema

The AMiner dataset contains three node types and four edge types:
- **Nodes**: Author (~1.69M), Paper (~3.19M), Venue (~3.9K)
- **Edges**: writes, written_by, published_in, publishes

## Project Structure

```
.
├── metapath2vec.py              # Phase 1: MetaPath2Vec embedding training
├── AcademicGraphDataLoader.py   # Data loading and heterogeneous graph construction
├── HeteroGraphPredictor.py      # Phase 2: GraphSAGE model with link prediction
├── metrics_utils.py             # Precision@k and Recall@k metrics
├── main.py                      # Training entry point
├── AcademicGraph_Predictor_Notebook.ipynb  # Full pipeline notebook with visualizations
└── finalds677_final_report.pdf  # Project report
```

## Requirements

- Python 3.9+
- PyTorch
- PyTorch Geometric
- PyTorch Lightning
- scikit-learn
- NumPy

## Usage

### Phase 1: Train MetaPath2Vec Embeddings

```bash
python metapath2vec.py
```

This downloads the AMiner dataset, creates train/val/test edge splits, and trains MetaPath2Vec embeddings. Output is saved to `./data/metapath2vec_run_<timestamp>/`.

### Phase 2: Train GraphSAGE Link Predictor

```bash
python main.py --pretrained_dir ./data/metapath2vec_run_<timestamp> \
               --dataset_path ./data/AMiner_data_storage \
               --epochs 10 \
               --batch_size 2048
```

### Metrics

The model is evaluated using:
- **AUC-ROC** and **Average Precision** for overall ranking quality
- **Precision@k** and **Recall@k** (k = 10, 50, 100, 500) for top-k recommendation quality

## Results

The GraphSAGE model achieves high precision at small k values, demonstrating strong performance for identifying the most likely author-paper connections. See the notebook and report for detailed results and visualizations.
