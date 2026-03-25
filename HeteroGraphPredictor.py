import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score
from torch.nn import Linear
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import negative_sampling

from metrics_utils import calculate_metrics_at_k


# Encoder modules from linkPredict.py
# Encoder modules from linkPredict.py
class AuthorEncoder(torch.nn.Module):
    def __init__(self, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = SAGEConv((-1, -1), hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)

    def forward(self, x_dict, edge_index_dict):
        # Process author nodes with paper information
        author_x = x_dict['author']

        # Message passing from authors to papers and back
        paper_messages = self.conv1(
            (x_dict['author'], x_dict['paper']),
            edge_index_dict[('author', 'writes', 'paper')]
        ).relu()

        # Final author representation
        author_x = self.conv2(
            (paper_messages, author_x),
            edge_index_dict[('paper', 'written_by', 'author')]
        )

        return author_x


class PaperEncoder(torch.nn.Module):
    def __init__(self, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = SAGEConv((-1, -1), hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)

    def forward(self, x_dict, edge_index_dict):
        # Process paper nodes with venue and author information
        paper_x = x_dict['paper']

        # Message passing from papers to venues and back
        venue_messages = self.conv1(
            (x_dict['paper'], x_dict['venue']),
            edge_index_dict[('paper', 'published_in', 'venue')]
        ).relu()

        # Final paper representation
        paper_x = self.conv2(
            (venue_messages, paper_x),
            edge_index_dict[('venue', 'publishes', 'paper')]
        )

        return paper_x


class EdgeDecoder(torch.nn.Module):
    def __init__(self, hidden_channels):
        super().__init__()
        self.lin1 = Linear(2 * hidden_channels, hidden_channels)
        self.lin2 = Linear(hidden_channels, 1)

    def forward(self, z_src, z_dst, edge_label_index):
        row, col = edge_label_index

        # Concatenate source and target node embeddings
        z = torch.cat([z_src[row], z_dst[col]], dim=-1)

        # Apply MLP to get prediction scores
        z = F.relu(self.lin1(z))
        z = self.lin2(z)

        return z.view(-1)


class HeteroGraphPredictor(pl.LightningModule):
    """Academic graph link prediction model with GNN layers"""

    def __init__(
            self,
            embedding_dim,
            hidden_dim,
            metadata,
            edge_types=None,
            lr=0.005,
            weight_decay=5e-5,
            dropout_rate=0.2,             # Venue encoder dropout
            pos_weight=1.5,               # Positive weight for BCE loss
            k_values=[10, 50, 100,500],       # K values for precision/recall metrics
            lr_scheduler_factor=0.5,      # Factor for reducing LR
            lr_scheduler_patience=3,      # Patience for LR scheduler
            lr_scheduler_min_lr=1e-6      # Minimum learning rate
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.metadata = metadata
        self.lr = lr
        self.weight_decay = weight_decay
        self.dropout_rate = dropout_rate
        self.pos_weight = pos_weight
        self.k_values = k_values
        self.lr_scheduler_factor = lr_scheduler_factor
        self.lr_scheduler_patience = lr_scheduler_patience
        self.lr_scheduler_min_lr = lr_scheduler_min_lr

        # Save hyperparameters for checkpointing
        self.save_hyperparameters(ignore=['metadata'])

        # Register supported edge types (relationships we want to predict)
        self.edge_types = edge_types or [
            ('author', 'writes', 'paper'),
            ('paper', 'published_in', 'venue')
        ]

        # GNN Encoders for specific node types
        self.author_encoder = AuthorEncoder(hidden_dim, hidden_dim)
        self.paper_encoder = PaperEncoder(hidden_dim, hidden_dim)

        # Simple encoder for venue nodes with configurable dropout
        self.venue_encoder = torch.nn.Sequential(
            torch.nn.Linear(embedding_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(self.dropout_rate)
        )

        # Edge decoders for each edge type
        self.edge_decoders = torch.nn.ModuleDict()
        for src_type, rel_type, dst_type in self.edge_types:
            key = f"{src_type}__{rel_type}__{dst_type}"
            self.edge_decoders[key] = EdgeDecoder(hidden_dim)

        # Initialize lists to store validation outputs
        self.val_step_outputs = []
        self.test_step_outputs = []

    def set_metadata(self, metadata):
        """Set metadata after initialization (useful for checkpoint loading)"""
        self.metadata = metadata
        return self
    def encode_nodes(self, x_dict, edge_index_dict):
        """Encode nodes using GNN encoders"""
        z_dict = {}

        # Use GNN encoders for author and paper
        z_dict['author'] = self.author_encoder(x_dict, edge_index_dict)
        z_dict['paper'] = self.paper_encoder(x_dict, edge_index_dict)

        # Use simple encoder for venue
        if 'venue' in x_dict:
            z_dict['venue'] = self.venue_encoder(x_dict['venue'])

        return z_dict

    def decode_edge(self, z_src, z_dst, edge_type, edge_label_index):
        """Decode edge using appropriate decoder"""
        src_type, rel_type, dst_type = edge_type
        key = f"{src_type}__{rel_type}__{dst_type}"

        # Check if we support this edge type
        if key not in self.edge_decoders:
            raise ValueError(f"Unsupported edge type: {edge_type}")

        decoder = self.edge_decoders[key]
        return decoder(z_src, z_dst, edge_label_index)

    def forward(self, x_dict, edge_index_dict, edge_label_index):
        """Forward pass with GNN encoder and edge decoder"""
        # Encode all node types
        z_dict = self.encode_nodes(x_dict, edge_index_dict)

        # Handle edge type specification
        if isinstance(edge_label_index, tuple):
            edge_type, edge_indices = edge_label_index
        else:
            # Default to the first edge type if not specified
            edge_type = self.edge_types[0]
            edge_indices = edge_label_index

        # Get source and destination node types
        src_type, rel_type, dst_type = edge_type

        # Decode the edge (predict link)
        return self.decode_edge(z_dict[src_type], z_dict[dst_type], edge_type, edge_indices)

    def training_step(self, batch, batch_idx):
        """Training step for a single batch"""
        total_loss = 0
        num_edges_processed = 0

        # Process each edge type
        for edge_type, batch_data in batch.items():
            # Get edge label index
            edge_label_index = batch_data[edge_type].edge_label_index
            edge_label = batch_data[edge_type].edge_label.float()

            # Forward pass
            pred = self(batch_data.x_dict, batch_data.edge_index_dict, (edge_type, edge_label_index))

            pos_weight = torch.tensor([self.pos_weight], device=edge_label.device)
            loss = F.binary_cross_entropy_with_logits(pred, edge_label, pos_weight=pos_weight)

            # Log metrics
            self.log(f"train_loss_{edge_type}", loss, prog_bar=True)
            total_loss += loss * len(edge_label)
            num_edges_processed += len(edge_label)

        # Average loss across edge types, weighted by batch size
        avg_loss = total_loss / (num_edges_processed if num_edges_processed > 0 else 1)
        self.log("train_loss", avg_loss)

        return avg_loss

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        """Validation step for a single batch"""
        # Main edge type
        main_edge_type = self.trainer.datamodule.data.link_pred_edge_type

        is_positive = (dataloader_idx % 2 == 0)

        # Get edge label index
        edge_label_index = batch[main_edge_type].edge_label_index

        # Forward pass
        pred = self(batch.x_dict, batch.edge_index_dict, (main_edge_type, edge_label_index))

        # Convert to probabilities
        pred_probs = pred.sigmoid()

        # Store for epoch end processing
        output = {
            "pred": pred_probs,
            "is_positive": is_positive,
            "edge_type": main_edge_type
        }

        self.val_step_outputs.append(output)
        return output

    # Import should remain at module level in the actual code
    # from metrics_utils import calculate_metrics_at_k

    def on_validation_epoch_end(self):
        """Process validation results at epoch end"""
        # Group outputs by edge type
        grouped_outputs = {}

        for output in self.val_step_outputs:
            edge_type = output["edge_type"]
            if edge_type not in grouped_outputs:
                grouped_outputs[edge_type] = {"pos": [], "neg": []}

            if output["is_positive"]:
                grouped_outputs[edge_type]["pos"].extend(output["pred"].cpu().numpy())
            else:
                grouped_outputs[edge_type]["neg"].extend(output["pred"].cpu().numpy())

        # Compute metrics for each edge type
        for edge_type, preds in grouped_outputs.items():
            if not preds["pos"] or not preds["neg"]:
                continue

            # Convert to numpy arrays
            pos_preds = np.array(preds["pos"])
            neg_preds = np.array(preds["neg"])

            # Combine predictions and labels
            all_preds = np.concatenate([pos_preds, neg_preds])
            all_labels = np.concatenate([
                np.ones(len(pos_preds)),
                np.zeros(len(neg_preds))
            ])

            # Compute standard metrics
            auc = roc_auc_score(all_labels, all_preds)
            ap = average_precision_score(all_labels, all_preds)

            # Compute precision@k and recall@k using configurable k values
            pk_rk_metrics = calculate_metrics_at_k(all_labels, all_preds, self.k_values)

            # Log all metrics
            self.log(f"val_auc_{edge_type}", auc, prog_bar=True)
            self.log(f"val_ap_{edge_type}", ap)

            for metric_name, value in pk_rk_metrics.items():
                self.log(f"val_{metric_name}_{edge_type}", value)

            # Log main metrics for the primary edge type
            for edge_tp in self.edge_types:
                if edge_tp == edge_type:
                    self.log(f"val_auc", auc)
                    self.log(f"val_ap", ap)

                    # Log precision@k and recall@k for main metrics
                    for k in self.k_values:
                        self.log(f"val_precision@{k}", pk_rk_metrics[f'precision@{k}'])
                        self.log(f"val_recall@{k}", pk_rk_metrics[f'recall@{k}'])
                    break

        # Clear outputs list
        self.val_step_outputs.clear()

    def test_step(self, batch, batch_idx, dataloader_idx=0):
        """Test step - Using direct implementation instead of calling validation_step"""
        # Main edge type
        main_edge_type = self.trainer.datamodule.data.link_pred_edge_type

        # Determine if positive or negative batch based on dataloader_idx
        # Even indices (0, 2...) are positive, odd indices (1, 3...) are negative
        is_positive = (dataloader_idx % 2 == 0)

        # Get edge label index
        edge_label_index = batch[main_edge_type].edge_label_index

        # Forward pass
        pred = self(batch.x_dict, batch.edge_index_dict, (main_edge_type, edge_label_index))

        # Convert to probabilities
        pred_probs = pred.sigmoid()

        # Store for epoch end processing
        output = {
            "pred": pred_probs,
            "is_positive": is_positive,
            "edge_type": main_edge_type
        }

        self.test_step_outputs.append(output)
        return output

    def on_test_epoch_end(self):
        """Process test results at epoch end with precision@k and recall@k metrics"""
        # Group outputs by edge type
        grouped_outputs = {}

        for output in self.test_step_outputs:
            edge_type = output["edge_type"]
            if edge_type not in grouped_outputs:
                grouped_outputs[edge_type] = {"pos": [], "neg": []}

            if output["is_positive"]:
                grouped_outputs[edge_type]["pos"].extend(output["pred"].cpu().numpy())
            else:
                grouped_outputs[edge_type]["neg"].extend(output["pred"].cpu().numpy())

        # Compute metrics for each edge type
        for edge_type, preds in grouped_outputs.items():
            if not preds["pos"] or not preds["neg"]:
                continue

            # Convert to numpy arrays
            pos_preds = np.array(preds["pos"])
            neg_preds = np.array(preds["neg"])

            # Combine predictions and labels
            all_preds = np.concatenate([pos_preds, neg_preds])
            all_labels = np.concatenate([
                np.ones(len(pos_preds)),
                np.zeros(len(neg_preds))
            ])

            # Compute standard metrics
            auc = roc_auc_score(all_labels, all_preds)
            ap = average_precision_score(all_labels, all_preds)

            # Compute precision@k and recall@k using configurable k values
            pk_rk_metrics = calculate_metrics_at_k(all_labels, all_preds, self.k_values)

            # Log all metrics with 'test' prefix
            self.log(f"test_auc_{edge_type}", auc, prog_bar=True)
            self.log(f"test_ap_{edge_type}", ap)

            for metric_name, value in pk_rk_metrics.items():
                self.log(f"test_{metric_name}_{edge_type}", value)

            # Log main metrics for the primary edge type
            for edge_tp in self.edge_types:
                if edge_tp == edge_type:
                    self.log(f"test_auc", auc)
                    self.log(f"test_ap", ap)

                    # Log precision@k and recall@k for main metrics
                    for k in self.k_values:
                        self.log(f"test_precision@{k}", pk_rk_metrics[f'precision@{k}'])
                        self.log(f"test_recall@{k}", pk_rk_metrics[f'recall@{k}'])
                    break

        # Clear outputs list
        self.test_step_outputs.clear()

    def configure_optimizers(self):
        """Configure optimizers with learning rate scheduler"""
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=self.lr_scheduler_factor,
            patience=self.lr_scheduler_patience,
            min_lr=self.lr_scheduler_min_lr,
            verbose=True
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": scheduler,
            "monitor": "val_auc"
        }