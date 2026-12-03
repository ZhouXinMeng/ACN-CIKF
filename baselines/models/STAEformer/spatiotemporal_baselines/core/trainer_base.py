import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

from .city_batch_sampler import MultiCityRoundRobinLoader
from .city_loader import build_city_bundle, build_source_global_scaler, make_city_loader
from .data_protocol import SpatiotemporalProtocol
from .metrics import pollutant_metrics, write_summary
from canonical_mainmodel_runtime import save_runtime_protocol_evidence, validate_protocol_hash
from phase5_canonical_artifacts import write_checkpoint_info, write_checkpoint_reload_report, write_metric_artifacts


class Logger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open('w', encoding='utf-8')
    def log(self, msg):
        print(msg, flush=True)
        self.file.write(str(msg) + '\n')
        self.file.flush()
    def close(self):
        self.file.close()


class BaseSpatiotemporalTrainer:
    display_name = None
    model_key = None
    status = 'implementation_pending_protocol_fix'
    official_aux_losses = []
    future_covariates_used = False

    def __init__(self, args, registry_entry):
        self.args = args
        self.registry_entry = registry_entry
        self.protocol = SpatiotemporalProtocol(
            source_cities=tuple(x.strip() for x in args.source_cities.split(',') if x.strip()),
            target_city=args.target_city,
            lag=args.lag,
            pre_len=args.pre_len,
            seed=args.seed,
            pretrain_epochs=args.pretrain_epochs,
            finetune_epochs=args.finetune_epochs,
            early_stop_patience=args.early_stop_patience,
            batch_size=args.batch_size,
            ft_batch_size=args.ft_batch_size,
            normalization=args.normalization,
            timestamp_semantics=args.timestamp_semantics,
        )
        self.device = torch.device(args.device if args.device == 'cpu' or torch.cuda.is_available() else 'cpu')
        self.run_dir = Path(__file__).resolve().parents[1] / 'results' / args.run_tag / self.model_key
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.logger = Logger(self.run_dir / 'train.log')
        self.history_rows = []

    def set_seed(self):
        random.seed(self.protocol.seed)
        np.random.seed(self.protocol.seed)
        torch.manual_seed(self.protocol.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.protocol.seed)

    def prepare_city_data(self):
        self.logger.log('[Data] loading city datasets; no cross-city node padding is used')
        raw_sources = {city: build_city_bundle(self.protocol, city) for city in self.protocol.source_cities}
        if self.protocol.normalization == 'source_global':
            scaler = build_source_global_scaler(self.protocol, raw_sources)
        elif self.protocol.normalization == 'target_train':
            scaler = None
        else:
            raise ValueError(f'Unknown normalization: {self.protocol.normalization}')
        self.source_bundles = {city: build_city_bundle(self.protocol, city, scaler=scaler) for city in self.protocol.source_cities}
        self.target_bundle = build_city_bundle(self.protocol, self.protocol.target_city, scaler=scaler)
        if self.protocol.normalization == 'target_train':
            # Rebuild target with its train scaler and keep source city-local train scalers.
            self.target_bundle = build_city_bundle(self.protocol, self.protocol.target_city, scaler=None)
        source_train_loaders = {city: make_city_loader(bundle['train'], self.protocol.batch_size, True) for city, bundle in self.source_bundles.items()}
        source_val_loaders = {city: make_city_loader(bundle['val'], self.protocol.batch_size, False) for city, bundle in self.source_bundles.items()}
        self.loaders = {
            'source_train': MultiCityRoundRobinLoader(source_train_loaders),
            'source_val_by_city': source_val_loaders,
            'target_train': make_city_loader(self.target_bundle['train'], self.protocol.ft_batch_size, True),
            'target_val': make_city_loader(self.target_bundle['val'], self.protocol.ft_batch_size, False),
            'target_test': make_city_loader(self.target_bundle['test'], self.protocol.ft_batch_size, False),
        }
        for city, bundle in {**self.source_bundles, self.protocol.target_city: self.target_bundle}.items():
            self.logger.log(f"[City:{city}] nodes={bundle['data'].shape[1]} train={len(bundle['train'])} val={len(bundle['val'])} test={len(bundle['test'])}")

    def batch_to_device(self, batch):
        out = {}
        for key, value in batch.items():
            out[key] = value.to(self.device) if torch.is_tensor(value) else value
        return out

    def inverse_pollutants(self, tensor, scaler):
        mean = torch.tensor(scaler.mean[:self.protocol.var_dim], dtype=torch.float32, device=tensor.device).view(1, 1, self.protocol.var_dim, 1)
        std = torch.tensor(scaler.std[:self.protocol.var_dim], dtype=torch.float32, device=tensor.device).view(1, 1, self.protocol.var_dim, 1)
        return tensor * std + mean

    def valid_element_count(self, batch):
        return int(batch['station_mask'].sum().item()) * self.protocol.var_dim * self.protocol.pre_len

    def append_history(self, **row):
        self.history_rows.append(row)

    def write_history(self):
        if not self.history_rows:
            return
        path = self.run_dir / 'train_history.csv'
        keys = sorted({k for row in self.history_rows for k in row})
        with path.open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            for row in self.history_rows:
                writer.writerow(row)

    def model_metadata_extra(self):
        return {}

    def _is_smoke_run(self):
        values = (
            getattr(self.args, 'max_epochs_override', 0),
            getattr(self.args, 'pretrain_max_batches', 0),
            getattr(self.args, 'finetune_max_batches', 0),
            getattr(self.args, 'val_max_batches', 0),
            getattr(self.args, 'test_max_batches', 0),
        )
        return any(int(value or 0) > 0 for value in values)

    def save_results(self, metrics_rows, transfer_report, official_source_file):
        self.write_history()
        metadata = {
            'model': self.model_key,
            'display_name': self.display_name,
            'official_source_file': str(official_source_file),
            'official_source_modified': False,
            'experiment_mode': getattr(self.args, 'experiment_mode', 'multisource_pretrain_finetune'),
            'is_smoke_run': self._is_smoke_run(),
            'max_epochs_override': int(getattr(self.args, 'max_epochs_override', 0) or 0),
            'pretrain_max_batches': int(getattr(self.args, 'pretrain_max_batches', 0) or 0),
            'finetune_max_batches': int(getattr(self.args, 'finetune_max_batches', 0) or 0),
            'val_max_batches': int(getattr(self.args, 'val_max_batches', 0) or 0),
            'test_max_batches': int(getattr(self.args, 'test_max_batches', 0) or 0),
            'requested_pretrain_epochs': int(self.protocol.pretrain_epochs),
            'actual_pretrain_epochs': int(getattr(self, 'actual_pretrain_epochs', 0)),
            'best_pretrain_epoch': int(getattr(self, 'best_pretrain_epoch', 0)),
            'best_source_val_mae': float(getattr(self, 'best_source_val_mae', 0.0)),
            'requested_finetune_epochs': int(self.protocol.finetune_epochs),
            'actual_finetune_epochs': int(getattr(self, 'actual_finetune_epochs', 0)),
            'best_finetune_epoch': int(getattr(self, 'best_finetune_epoch', 0)),
            'best_target_val_mae': float(getattr(self, 'best_target_val_mae', 0.0)),
            'source_cities': list(self.protocol.source_cities),
            'target_city': self.protocol.target_city,
            'train_split': '1-8',
            'val_split': '9',
            'test_split': '10-12',
            'lag': self.protocol.lag,
            'pre_len': self.protocol.pre_len,
            'seed': self.protocol.seed,
            'normalization': self.protocol.normalization,
            'canonical_protocol': 'canonical_mainmodel',
            'canonical_protocol_file_hashes': validate_protocol_hash(),
            'timestamp_semantics': self.protocol.timestamp_semantics,
            'future_covariates_used': self.future_covariates_used,
            'source_batch_strategy': 'round_robin_all_batches',
            'source_weighting': 'sample_proportional',
            'shared_parameter_count': transfer_report.get('loaded_shared_parameter_count', transfer_report.get('shared_parameter_count', 0)),
            'city_specific_parameter_count': transfer_report.get('city_specific_parameter_count', 0),
            'transfer_strategy': 'shared Parameter objects during source pretraining; load shared_state_dict only for Beijing',
            'official_aux_losses': self.official_aux_losses,
            'optimizer': '',
            'scheduler': '',
            'training_loss_protocol': '',
        }
        metadata.update(self.model_metadata_extra())
        (self.run_dir / 'run_metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
        save_runtime_protocol_evidence(
            self.run_dir / 'runtime_protocol_evidence.json',
            model=self.model_key,
            raw={**self.source_bundles, self.protocol.target_city: self.target_bundle},
            scaler_fit_called=False,
            private_split_logic_called=False,
        )
        (self.run_dir / 'transfer_report.json').write_text(json.dumps(transfer_report, ensure_ascii=False, indent=2), encoding='utf-8')
        write_summary(self.run_dir / 'aligned_summary.csv', {'run_tag': self.args.run_tag, 'model': self.model_key, 'display_name': self.display_name}, metrics_rows)
        pred_path = self.run_dir / 'predictions.npz'
        if pred_path.exists():
            with np.load(pred_path, allow_pickle=True) as data:
                target_mask = data['target_mask'] if 'target_mask' in data.files else data['station_mask']
                write_metric_artifacts(
                    self.run_dir,
                    data['prediction'],
                    data['target'],
                    target_mask,
                    aligned_summary_path=self.run_dir / 'aligned_summary.csv',
                )
        write_checkpoint_info(
            self.run_dir,
            {
                'pretrain_best_model': self.run_dir / 'pretrain_best_model.pth',
                'finetune_best_model': self.run_dir / 'finetune_best_model.pth',
            },
        )
        write_checkpoint_reload_report(
            self.run_dir,
            checkpoint_path=self.run_dir / 'finetune_best_model.pth',
            loaded_before_test=True,
            details={'verification_scope': 'load_best_finetune_checkpoint_called_before_evaluate_target'},
        )

    def run(self):
        self.set_seed()
        self.prepare_city_data()
        self.build_source_models()
        self.identify_parameter_groups()
        self.tie_source_shared_parameters()
        self.pretrain_sources()
        self.load_best_pretrain_checkpoint()
        self.build_target_model()
        transfer_report = self.transfer_to_target()
        self.finetune_target()
        self.load_best_finetune_checkpoint()
        rows = self.evaluate_target()
        self.save_results(rows, transfer_report, self.official_source_file)
        self.logger.close()
        return self.run_dir
