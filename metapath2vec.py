import os
import os.path as osp
import torch
import random
import numpy as np
import torch_geometric
from torch_geometric.datasets import AMiner
from torch_geometric.nn import MetaPath2Vec  # Corrected import
from torch_geometric.transforms import RandomLinkSplit
from datetime import datetime
import logging

"""
MetaPath2Vec Training with Proper Edge Splitting (Phase 1)

This script:
1. Loads the AMiner dataset
2. Creates train/val/test edge splits with RandomLinkSplit for a specific link type.
3. Saves these split edge indices for later use in a downstream link prediction task (Phase 2).
4. Trains a MetaPath2Vec model ONLY on the graph structure derived from the training split 
   (i.e., train_data, which has val/test links of the target type removed).
5. Saves the resulting MetaPath2Vec model's global embedding table and its state_dict.

This approach prevents data leakage when these embeddings are later used as features
for a link prediction model that will be evaluated on the held-out val/test links.
"""

# ---- 1. Setup and Configuration ----
# Set fixed seeds for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Settings
EMBEDDING_DIM = 128
WALK_LENGTH = 50
CONTEXT_SIZE = 7
WALKS_PER_NODE = 5
NUM_NEGATIVE_SAMPLES = 5
BATCH_SIZE = 256  # Batch size for MetaPath2Vec loader
NUM_WORKERS = 0  # Set to 0 for Windows/simpler debugging, >0 for Linux if I/O bound
LEARNING_RATE = 0.001
NUM_EPOCHS = 5  # Increase for better embeddings
VAL_RATIO = 0.1  # Proportion of links for validation
TEST_RATIO = 0.2  # Proportion of links for testing

# Define edge type for link prediction
LINK_PREDICTION_EDGE_TYPE = ('author', 'writes', 'paper')
REVERSE_EDGE_TYPE = ('paper', 'written_by', 'author')

# Metapath definition (author-paper-venue-paper-author)
METAPATH = [
    ('author', 'writes', 'paper'),
    ('paper', 'published_in', 'venue'),
    ('venue', 'publishes', 'paper'),
    ('paper', 'written_by', 'author'),
]

# Create output directory with timestamp
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = f'./data/metapath2vec_run_{timestamp}'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(osp.join(OUTPUT_DIR, "metapath2vec_phase1.log")),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Log configuration
logger.info(f"PyG version: {torch_geometric.__version__}")
logger.info(f"Output directory: {OUTPUT_DIR}")
logger.info(f"Configuration: EMBEDDING_DIM={EMBEDDING_DIM}, WALK_LENGTH={WALK_LENGTH}, CONTEXT_SIZE={CONTEXT_SIZE}")
logger.info(f"WALKS_PER_NODE={WALKS_PER_NODE}, NUM_NEGATIVE_SAMPLES={NUM_NEGATIVE_SAMPLES}")
logger.info(f"BATCH_SIZE={BATCH_SIZE}, NUM_WORKERS={NUM_WORKERS}, LEARNING_RATE={LEARNING_RATE}")
logger.info(f"NUM_EPOCHS={NUM_EPOCHS}, VAL_RATIO={VAL_RATIO}, TEST_RATIO={TEST_RATIO}")
logger.info(f"LINK_PREDICTION_EDGE_TYPE={LINK_PREDICTION_EDGE_TYPE}")
logger.info(
    f"REVERSE_EDGE_TYPE for split: {REVERSE_EDGE_TYPE if REVERSE_EDGE_TYPE in AMiner(osp.join(osp.dirname(osp.realpath(__file__)), '../../data/AMiner_check')).get(0).edge_types else 'Not explicitly used/found'}")
logger.info(f"METAPATH={METAPATH}")
logger.info(f"SEED={SEED}")


# ---- 2. Load Data and Create Edge Splits ----
def load_data_and_create_splits(data_path_root):
    """
    Load the AMiner dataset and create train/val/test edge splits for link prediction.
    Returns train_data (graph for MetaPath2Vec), and edge_splits (dict of link indices for Phase 2).
    """
    logger.info("Loading AMiner dataset...")
    try:
        # Ensure path is robust or make it an argument
        # path = osp.join(osp.dirname(osp.realpath(__file__)), '../../data/AMiner_source')
        dataset = AMiner(data_path_root)  # Use the passed root
        data = dataset[0]

        # Print dataset statistics
        logger.info(f"Dataset loaded successfully from: {data_path_root}")
        logger.info(f"Number of node types: {len(data.node_types)}")
        for node_type in data.node_types:
            logger.info(f"  {node_type}: {data[node_type].num_nodes} nodes")

        logger.info(f"Number of edge types: {len(data.edge_types)}")
        for edge_type_key, edge_idx_tensor in data.edge_index_dict.items():
            logger.info(f"  {edge_type_key}: {edge_idx_tensor.size(1)} edges")

        if LINK_PREDICTION_EDGE_TYPE not in data.edge_index_dict:
            logger.error(
                f"Critical: Edge type {LINK_PREDICTION_EDGE_TYPE} for link prediction not found in the dataset!")
            raise ValueError(f"Edge type {LINK_PREDICTION_EDGE_TYPE} not found.")

        rev_edge_type_for_split = None
        if REVERSE_EDGE_TYPE in data.edge_types:
            rev_edge_type_for_split = REVERSE_EDGE_TYPE
            logger.info(f"Using explicit reverse edge type for split: {rev_edge_type_for_split}")
        else:
            logger.warning(
                f"Reverse edge type {REVERSE_EDGE_TYPE} not found. Proceeding with rev_edge_types=None in RandomLinkSplit.")

        logger.info("Creating train/val/test edge splits using RandomLinkSplit...")
        transform = RandomLinkSplit(
            num_val=VAL_RATIO,
            num_test=TEST_RATIO,
            is_undirected=False,  # Important for directed link prediction
            add_negative_train_samples=True,  # Get negative samples for all splits
            edge_types=[LINK_PREDICTION_EDGE_TYPE],
            rev_edge_types=[rev_edge_type_for_split] if rev_edge_type_for_split else None
        )

        train_data, val_data, test_data = transform(data.clone())  # Use a clone to keep original 'data' intact

        # Log statistics of train_data (the graph MetaPath2Vec will see)
        logger.info("--- train_data statistics after RandomLinkSplit ---")
        for node_type in train_data.node_types:
            logger.info(f"  train_data '{node_type}': {train_data[node_type].num_nodes} nodes")
        for edge_type_key, edge_idx_tensor in train_data.edge_index_dict.items():
            logger.info(f"  train_data {edge_type_key}: {edge_idx_tensor.size(1)} edges")
        logger.info(f"  train_data.num_nodes_dict: {train_data.num_nodes_dict}")
        logger.info("----------------------------------------------------")

        # Extract positive and negative edges for future evaluation of a link predictor
        # These are the *supervision links* from the splits.
        # train_data from RandomLinkSplit also contains edge_label and edge_label_index for training links.

        edge_type_supervision = LINK_PREDICTION_EDGE_TYPE  # This is the key in the split data objects

        train_pos_links = train_data[edge_type_supervision].edge_label_index[:,
                          train_data[edge_type_supervision].edge_label == 1]

        val_pos_links = val_data[edge_type_supervision].edge_label_index[:,
                        val_data[edge_type_supervision].edge_label == 1]
        val_neg_links = val_data[edge_type_supervision].edge_label_index[:,
                        val_data[edge_type_supervision].edge_label == 0]

        test_pos_links = test_data[edge_type_supervision].edge_label_index[:,
                         test_data[edge_type_supervision].edge_label == 1]
        test_neg_links = test_data[edge_type_supervision].edge_label_index[:,
                         test_data[edge_type_supervision].edge_label == 0]

        edge_splits_for_downstream = {
            'train_pos': train_pos_links,  # These are positive links from training split for GNN training
            'val_pos': val_pos_links,
            'val_neg': val_neg_links,
            'test_pos': test_pos_links,
            'test_neg': test_neg_links
        }

        logger.info(f"Edge splits created successfully for downstream tasks.")
        logger.info(f"  Train supervision positive links for GNN: {train_pos_links.size(1)}")
        logger.info(
            f"  Validation supervision links: {val_pos_links.size(1)} positive, {val_neg_links.size(1)} negative")
        logger.info(f"  Test supervision links: {test_pos_links.size(1)} positive, {test_neg_links.size(1)} negative")

        return train_data, edge_splits_for_downstream  # train_data is the graph for MetaPath2Vec

    except Exception as e:
        logger.error(f"Error in load_data_and_create_splits: {str(e)}", exc_info=True)
        raise


# ---- 3. Train MetaPath2Vec ----
def train_metapath2vec_model(train_graph_data, device):
    """
    Train a MetaPath2Vec model on the provided training graph data.
    Returns the trained model.
    """
    logger.info("Initializing MetaPath2Vec model...")
    try:
        # train_graph_data already contains the correct num_nodes_dict for its structure
        if not hasattr(train_graph_data, 'num_nodes_dict') or not train_graph_data.num_nodes_dict:
            logger.error("train_graph_data is missing num_nodes_dict. Cannot initialize MetaPath2Vec.")
            raise ValueError("train_graph_data must have a valid num_nodes_dict.")
        if not hasattr(train_graph_data, 'edge_index_dict') or not train_graph_data.edge_index_dict:
            logger.error("train_graph_data is missing edge_index_dict. Cannot initialize MetaPath2Vec.")
            raise ValueError("train_graph_data must have a valid edge_index_dict.")


        required_types_for_metapath = set()
        for s, _, d in METAPATH:
            required_types_for_metapath.add(s)
            required_types_for_metapath.add(d)

        missing_or_empty_types = [
            rt for rt in required_types_for_metapath
            if rt not in train_graph_data.num_nodes_dict or train_graph_data.num_nodes_dict[rt] == 0
        ]
        if missing_or_empty_types:
            logger.error(
                f"Metapath requires node types {missing_or_empty_types} which are missing or have 0 nodes in train_graph_data.num_nodes_dict: {train_graph_data.num_nodes_dict}")
            raise ValueError("Metapath cannot be traversed in the provided training graph.")

        logger.info(f"Training MetaPath2Vec with num_nodes_dict: {train_graph_data.num_nodes_dict}")
        logger.info(f"Training MetaPath2Vec with edge_index_dict keys: {list(train_graph_data.edge_index_dict.keys())}")

        model = MetaPath2Vec(
            train_graph_data.edge_index_dict,  # Use the graph structure from the training split
            embedding_dim=EMBEDDING_DIM,
            metapath=METAPATH,
            walk_length=WALK_LENGTH,
            context_size=CONTEXT_SIZE,
            walks_per_node=WALKS_PER_NODE,
            num_negative_samples=NUM_NEGATIVE_SAMPLES,
            num_nodes_dict=train_graph_data.num_nodes_dict,  # CRITICAL FIX
            sparse=True
        ).to(device)

        loader = model.loader(batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
        if len(loader) == 0:
            logger.warning("MetaPath2Vec loader is empty! This suggests no walks were generated. "
                           "Check if the METAPATH is valid for the structure of train_graph_data "
                           " (e.g., enough connectivity, node types present).")
            # Depending on strictness, you might want to raise an error here.
            # For now, we'll let it proceed, but training won't happen.

        optimizer = torch.optim.SparseAdam(list(model.parameters()), lr=LEARNING_RATE)

        log_steps = max(1, len(loader) // 10 if len(loader) > 0 else 10)  # Log ~10 times per epoch

        logger.info("Starting MetaPath2Vec model training...")
        for epoch in range(1, NUM_EPOCHS + 1):
            model.train()
            epoch_total_loss_sum = 0.0
            epoch_total_samples = 0

            # For logging within log_steps
            current_log_period_loss_sum = 0.0
            current_log_period_samples = 0

            if len(loader) == 0:
                logger.warning(f"Epoch {epoch}/{NUM_EPOCHS}: Skipping training as loader is empty.")
                continue

            for i, (pos_rw, neg_rw) in enumerate(loader):
                optimizer.zero_grad()
                pos_rw = pos_rw.to(device)
                neg_rw = neg_rw.to(device)
                loss = model.loss(pos_rw, neg_rw)

                if torch.isnan(loss) or torch.isinf(loss):
                    logger.warning(
                        f"Epoch {epoch}, Step {i + 1}: NaN/Inf loss detected. Value: {loss.item()}. Skipping batch update.")
                    continue

                loss.backward()
                optimizer.step()

                batch_loss_value = loss.item()
                num_samples_in_batch = pos_rw.size(0)  # Number of positive pairs processed by model.loss

                epoch_total_loss_sum += batch_loss_value * num_samples_in_batch
                epoch_total_samples += num_samples_in_batch
                current_log_period_loss_sum += batch_loss_value * num_samples_in_batch
                current_log_period_samples += num_samples_in_batch

                if (i + 1) % log_steps == 0 or (i + 1) == len(loader):
                    avg_loss_for_log_period = current_log_period_loss_sum / current_log_period_samples if current_log_period_samples > 0 else float(
                        'nan')
                    logger.info(f"  Epoch: {epoch}/{NUM_EPOCHS}, Step: {i + 1:05d}/{len(loader)}, "
                                f"Avg Loss (current log period): {avg_loss_for_log_period:.4f}")
                    current_log_period_loss_sum = 0.0
                    current_log_period_samples = 0

            avg_epoch_loss = epoch_total_loss_sum / epoch_total_samples if epoch_total_samples > 0 else float('nan')
            logger.info(f"Epoch Summary: {epoch}/{NUM_EPOCHS}, Avg Loss for Epoch: {avg_epoch_loss:.4f}")

        return model

    except Exception as e:
        logger.error(f"Error during MetaPath2Vec training: {str(e)}", exc_info=True)
        raise


# ---- 4. Save Results ----
def save_results(model, edge_splits, device='cpu'):
    """
    Saves MetaPath2Vec model embeddings, state dict, and edge splits.
    """
    try:
        logger.info("Saving Phase 1 results...")

        # Save embeddings
        if hasattr(model, 'embedding') and isinstance(model.embedding, torch.nn.Embedding):
            embs = model.embedding.weight.data.to(device).clone()
            emb_file = f'mp2v_{METAPATH}_embs_dim{EMBEDDING_DIM}.pt'
            torch.save(embs, osp.join(OUTPUT_DIR, emb_file))
            logger.info(f"Saved embeddings to {emb_file} (shape: {embs.shape})")
        else:
            logger.error("Embedding layer not found. Cannot save embeddings.")

        # Save model state dict
        model_file = f'mp2v_{METAPATH}_model_dim{EMBEDDING_DIM}.pt'
        torch.save(model.state_dict(), osp.join(OUTPUT_DIR, model_file))
        logger.info(f"Saved model state dict to {model_file}")

        # Save edge splits
        splits_file = 'link_pred_splits.pt'
        torch.save(edge_splits, osp.join(OUTPUT_DIR, splits_file))
        logger.info(f"Saved link prediction splits to {splits_file}")

        # Save configuration
        config = {
            'emb_dim': EMBEDDING_DIM,
            'walk_len': WALK_LENGTH,
            'ctx_size': CONTEXT_SIZE,
            'walks_per_node': WALKS_PER_NODE,
            'neg_samples': NUM_NEGATIVE_SAMPLES,
            'metapath': METAPATH,
            'lp_edge_type': LINK_PREDICTION_EDGE_TYPE,
            'rev_edge_type': REVERSE_EDGE_TYPE if REVERSE_EDGE_TYPE in AMiner(
                osp.join(osp.dirname(osp.realpath(__file__)), '../../data/AMiner_check')).get(0).edge_types else None,
            'val_ratio': VAL_RATIO,
            'test_ratio': TEST_RATIO,
            'seed': SEED,
            'epochs': NUM_EPOCHS,
            'lr': LEARNING_RATE,
            'batch_size': BATCH_SIZE
        }
        torch.save(config, osp.join(OUTPUT_DIR, 'config.pt'))
        logger.info(f"Saved configuration to config.pt")

        logger.info(f"All results saved to: {OUTPUT_DIR}")

    except Exception as e:
        logger.error(f"Error saving results: {str(e)}", exc_info=True)
        raise


# ---- 5. Main Execution ----
def main():
    # Determine device
    if torch.cuda.is_available():
        selected_device = torch.device('cuda')
    elif hasattr(torch_geometric, 'is_xpu_available') and torch_geometric.is_xpu_available():
        selected_device = torch.device('xpu')
    else:
        selected_device = torch.device('cpu')
    logger.info(f"Selected device for MetaPath2Vec training: {selected_device}")

    try:
        logger.info("--- Starting MetaPath2Vec Training (Phase 1) ---")

        # Define AMiner dataset path (make this configurable if needed)
        aminer_data_path_root = './data/AMiner_data_storage'  # Or your preferred path
        if not osp.exists(aminer_data_path_root):
            logger.info(f"AMiner data path {aminer_data_path_root} does not exist. PyG will attempt to download.")

        # 1. Load data and create edge splits
        train_data_for_mp2v, edge_splits_for_lp = load_data_and_create_splits(aminer_data_path_root)
        # 2. Train MetaPath2Vec model on the train_graph_data
        trained_mp2v_model = train_metapath2vec_model(train_data_for_mp2v.to(selected_device), selected_device)
        # 3. Save results for Phase 2 (downstream link prediction)
        save_results(trained_mp2v_model, edge_splits_for_lp)

        logger.info("--- MetaPath2Vec Training (Phase 1) completed successfully! ---")

    except Exception as e:
        logger.error(f"Error in main execution: {str(e)}", exc_info=True)



if __name__ == "__main__":
    main()