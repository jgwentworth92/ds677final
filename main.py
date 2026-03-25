# In your main.py or a new file
import warnings

from AcademicGraphDataLoader import AcademicGraphDataModule
from HeteroGraphPredictor import HeteroGraphPredictor

import pytorch_lightning as pl
from argparse import ArgumentParser
from datetime import datetime
import os
import torch

warnings.filterwarnings("ignore")
def main(args=None):
    # Parse arguments
    if args is None:
        parser = ArgumentParser()
        parser.add_argument('--pretrained_dir', type=str, default='./data/metapath2vec_run_20250509_212140')
        parser.add_argument('--dataset_path', type=str, default='./data/AMiner_data_storage')
        parser.add_argument('--output_dir', type=str, default=None)
        parser.add_argument('--epochs', type=int, default=10)
        parser.add_argument('--batch_size', type=int, default=2048)

        args = parser.parse_args()

    # Performance optimizations
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision('high')
        torch.backends.cudnn.benchmark = True
        torch.cuda.empty_cache()

    # Create output directory
    if args.output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output_dir = f'./data/GNNSAGE_{timestamp}'
    os.makedirs(args.output_dir, exist_ok=True)

    # Create data module - reusing existing code
    data_module = AcademicGraphDataModule(
        pretrained_dir=args.pretrained_dir,
        dataset_path=args.dataset_path,
        batch_size=args.batch_size,
        num_workers=4,
        pin_memory=torch.cuda.is_available()
    )

    # Prepare data
    data_module.prepare_data()
    data_module.setup()


    model = HeteroGraphPredictor(
        embedding_dim=data_module.get_embedding_dim(),
        hidden_dim=data_module.get_embedding_dim(),
        metadata=data_module.get_metadata(),
        edge_types=data_module.pred_edge_types,
        lr=0.001,
        weight_decay=5e-5
    )

    # Define which precision@k value to monitor
    precision_k_metric = 'val_precision@10'  # You can change to @50 or @100 based on your needs

    # Set up enhanced callbacks with precision@k monitoring
    callbacks = [
        # Checkpoint based on AUC
        pl.callbacks.ModelCheckpoint(
            dirpath=args.output_dir,
            filename='auc-model-{epoch:02d}-{val_auc:.4f}',
            monitor='val_auc',
            mode='max',
            save_top_k=1,
            verbose=True
        ),
        # Add new checkpoint based on precision@k
        pl.callbacks.ModelCheckpoint(
            dirpath=args.output_dir,
            filename=f'prec-model-{{epoch:02d}}-{{{precision_k_metric}:.4f}}',
            monitor=precision_k_metric,
            mode='max',
            save_top_k=1,
            verbose=True
        ),
        # Early stopping based on AUC
        pl.callbacks.EarlyStopping(
            monitor='val_auc',
            patience=2,
            mode='max',
            verbose=True
        ),
        # Add a metrics logger callback
        pl.callbacks.LearningRateMonitor(logging_interval='epoch'),
        # Custom callback to print metrics summary after validation
        MetricsSummaryCallback()
    ]

    # Set up logger
    logger = pl.loggers.TensorBoardLogger(
        save_dir=args.output_dir,
        name='lightning_logs'
    )

    # Create trainer
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=100,
        devices=1 if torch.cuda.is_available() else None,
        accelerator="auto",
        precision="16-mixed" if torch.cuda.is_available() else "32",
        gradient_clip_val=0.5,
        deterministic=False,
    )

    # Train model
    trainer.fit(model, data_module)

    # Test model
    trainer.test(model, data_module)

    return model, trainer


# Custom callback to print metrics summary
class MetricsSummaryCallback(pl.callbacks.Callback):
    def on_validation_end(self, trainer, pl_module):
        metrics = trainer.callback_metrics
        print(f"\nEpoch {trainer.current_epoch} metrics:")
        print(f"  AUC={metrics.get('val_auc', 0):.4f}")
        print(f"  AP={metrics.get('val_ap', 0):.4f}")
        print(f"  P@10={metrics.get('val_precision@10', 0):.4f}")
        print(f"  P@50={metrics.get('val_precision@50', 0):.4f}")
        print(f"  R@10={metrics.get('val_recall@10', 0):.4f}")
        print(f"  R@50={metrics.get('val_recall@50', 0):.4f}")


if __name__ == "__main__":
    main()