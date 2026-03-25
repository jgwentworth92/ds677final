import logging
import os.path as osp

import pytorch_lightning as pl
import torch
from torch_geometric.data import HeteroData
from torch_geometric.datasets import AMiner
from torch_geometric.loader import LinkNeighborLoader

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger(__name__)


def load_embeddings(pretrained_dir):
    """Load pretrained embeddings, configuration, and edge splits"""
    logger.info(f"Loading MetaPath2Vec data from: {pretrained_dir}")

    # Load configuration
    config_path = osp.join(pretrained_dir, 'config.pt')
    if not osp.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found at {config_path}")

    config = torch.load(config_path)
    logger.info(f"Loaded configuration with keys: {list(config.keys())}")

    # Load embeddings
    emb_file = f'metapath2vec_GLOBAL_embeddings_dim128.pt'
    emb_path = osp.join(pretrained_dir, emb_file)

    if not osp.exists(emb_path):
        raise FileNotFoundError(f"Embeddings file not found at {emb_path}")

    embeddings = torch.load(emb_path)
    logger.info(f"Loaded embeddings with shape: {embeddings.shape}")

    # Load edge splits for link prediction
    splits_path = osp.join(pretrained_dir, 'link_pred_splits.pt')
    if not osp.exists(splits_path):
        raise FileNotFoundError(f"Edge splits file not found at {splits_path}")

    edge_splits = torch.load(splits_path)
    logger.info(f"Loaded edge splits with keys: {list(edge_splits.keys())}")

    return embeddings, config, edge_splits


class HeteroEmbeddingData:
    """Process heterogeneous embeddings for graph modeling"""

    def __init__(self, embeddings, config, edge_splits, dataset_path):
        """Initialize with pre-trained embeddings and edge splits"""
        self.embeddings = embeddings
        self.config = config
        self.edge_splits = edge_splits
        self.dataset_path = dataset_path

        # Get link prediction edge type from config
        self.link_pred_edge_type = tuple(config['link_prediction_edge_type'])

        # Load original dataset to get metadata
        self.load_dataset()

        # Calculate node type offsets for embedding lookup
        self.calculate_offsets()

    def load_dataset(self):
        """Load the original dataset to get structure and metadata"""
        logger.info(f"Loading AMiner dataset from: {self.dataset_path}")
        dataset = AMiner(self.dataset_path)
        self.data = dataset[0]

        # Store metadata for later use
        self.metadata = self.data.metadata()
        self.node_types = self.data.node_types

        # Store number of nodes per type
        self.num_nodes_dict = {}
        for node_type in self.node_types:
            self.num_nodes_dict[node_type] = self.data[node_type].num_nodes

        logger.info(f"Dataset loaded with node types: {self.node_types}")
        logger.info(f"Number of nodes per type: {self.num_nodes_dict}")

    def calculate_offsets(self):
        """Calculate offsets for each node type in the embeddings tensor"""
        self.node_type_offsets = {}
        offset = 0

        # Use same node types order as in config to ensure correct offsets
        for node_type in self.node_types:
            self.node_type_offsets[node_type] = offset
            offset += self.num_nodes_dict[node_type]

        logger.info(f"Node type offsets: {self.node_type_offsets}")

    def get_embeddings(self, node_type, indices=None):
        """Get embeddings for specific node type, optionally filtered by indices"""
        offset = self.node_type_offsets[node_type]
        count = self.num_nodes_dict[node_type]

        # Get all embeddings for this node type
        if indices is None:
            return self.embeddings[offset:offset + count]

        # Get embeddings for specific indices
        global_indices = indices + offset
        return self.embeddings[global_indices]

    def to_hetero_data(self):
        """Convert to a HeteroData object for link prediction"""
        hetero_data = HeteroData()

        # Add node features from embeddings
        for node_type in self.node_types:
            hetero_data[node_type].x = self.get_embeddings(node_type)

        # Add original edge structure excluding the link prediction edge type
        # This ensures we don't include test edges in the graph structure
        for edge_type, edge_index in self.data.edge_index_dict.items():
            # Skip link prediction edge type as we'll add train edges only
            if edge_type == self.link_pred_edge_type:
                continue
            hetero_data[edge_type].edge_index = edge_index.clone()

        # Add train positive edges for the link prediction edge type
        src_type, rel_type, dst_type = self.link_pred_edge_type
        train_pos = self.edge_splits['train_pos']
        hetero_data[src_type, rel_type, dst_type].edge_index = train_pos.clone()

        # Store validation and test edge indices for evaluation
        hetero_data.val_pos = self.edge_splits['val_pos']
        hetero_data.val_neg = self.edge_splits['val_neg']
        hetero_data.test_pos = self.edge_splits['test_pos']
        hetero_data.test_neg = self.edge_splits['test_neg']

        # Store link prediction edge type for convenience
        hetero_data.link_pred_edge_type = self.link_pred_edge_type

        logger.info("Created HeteroData object with node features and edge structure")
        return hetero_data


class AcademicGraphDataModule(pl.LightningDataModule):
    """Academic graph data processing for PyTorch Lightning"""

    def __init__(self, pretrained_dir, dataset_path, batch_size=1024,
                 num_neighbors=[10, 5], num_workers=0, pin_memory=False):
        super().__init__()
        self.pretrained_dir = pretrained_dir
        self.dataset_path = dataset_path
        self.batch_size = batch_size
        self.num_neighbors = num_neighbors
        self.num_workers = num_workers
        self.persistent_workers = num_workers > 0
        self.pin_memory = pin_memory
        self.data = None
        self.edge_types = None
        self.embeddings = None
        self.config = None
        self.edge_splits = None

    def prepare_data(self):
        # Load embeddings and config - this runs once on the main process
        self.embeddings, self.config, self.edge_splits = load_embeddings(self.pretrained_dir)

    def setup(self, stage=None):
        # Process data for use in DataLoaders - runs once per GPU
        data_handler = HeteroEmbeddingData(self.embeddings, self.config, self.edge_splits, self.dataset_path)
        self.data = data_handler.to_hetero_data()

        # Ensure edge_type is a tuple, not a list
        self.data.link_pred_edge_type = tuple(self.data.link_pred_edge_type)

        # Get available edge types
        self.edge_types = list(self.data.edge_index_dict.keys())
        logger.info(f"Available edge types: {self.edge_types}")

        # Determine edge types to use for prediction
        self.pred_edge_types = []
        for edge_type in self.edge_types:
            # Include edge types except for reverse ones
            if edge_type[1] not in ['rev_writes', 'rev_published_in', 'written_by', 'publishes']:
                self.pred_edge_types.append(edge_type)

        logger.info(f"Using edge types for prediction: {self.pred_edge_types}")

    def _create_loader(self, edge_type, edge_index, shuffle):
        """Create dataloader for a specific edge type and indices"""
        return LinkNeighborLoader(
            self.data,
            num_neighbors=self.num_neighbors,
            batch_size=self.batch_size,
            edge_label_index=(edge_type, edge_index),
            shuffle=shuffle,
            neg_sampling_ratio=1.0 if shuffle else 0.0,  # Use negative sampling only for training
            num_workers=self.num_workers,
            persistent_workers=self.persistent_workers,
            pin_memory=self.pin_memory
        )

    def train_dataloader(self):
        """Return a list of dataloaders for training, one per edge type"""
        train_loaders = {}

        for edge_type in self.pred_edge_types:
            if edge_type not in self.data.edge_index_dict:
                continue

            train_loaders[edge_type] = self._create_loader(
                edge_type,
                self.data[edge_type].edge_index,
                shuffle=True
            )

        return train_loaders

    def val_dataloader(self):
        """Return dataloaders for validation"""
        val_loaders = {}

        # Main link prediction edge type validation
        main_edge_type = self.data.link_pred_edge_type

        # Positive edges
        val_loaders[f"{main_edge_type}_pos"] = self._create_loader(
            main_edge_type,
            self.data.val_pos,
            shuffle=False
        )

        # Negative edges
        val_loaders[f"{main_edge_type}_neg"] = self._create_loader(
            main_edge_type,
            self.data.val_neg,
            shuffle=False
        )

        return val_loaders

    def test_dataloader(self):
        """Return dataloaders for testing"""
        test_loaders = {}

        # Main link prediction edge type testing
        main_edge_type = self.data.link_pred_edge_type

        # Positive edges
        test_loaders[f"{main_edge_type}_pos"] = self._create_loader(
            main_edge_type,
            self.data.test_pos,
            shuffle=False
        )

        # Negative edges
        test_loaders[f"{main_edge_type}_neg"] = self._create_loader(
            main_edge_type,
            self.data.test_neg,
            shuffle=False
        )

        return test_loaders

    def get_embedding_dim(self):
        """Get the embedding dimension"""
        return self.config['embedding_dim']

    def get_metadata(self):
        """Get graph metadata"""
        return self.data.metadata()

    def get_num_nodes_by_type(self):
        """Get number of nodes by type"""
        return {node_type: self.data[node_type].x.size(0) for node_type in self.data.node_types}



