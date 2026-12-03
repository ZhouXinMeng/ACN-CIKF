import torch

from spatiotemporal_baselines.adapters.staeformer_adapter import STAEformerAdapter
from spatiotemporal_baselines.core.trainer_base import BaseSpatiotemporalTrainer
from spatiotemporal_baselines.trainers._transfer_utils import (
    _epoch_limit, _loader_iter, _max_batches, _real_mae, _save_predictions_npz,
    classify_parameters, extract_city_private_state_dict, extract_shared_state_dict,
    finite_gradients, load_shared_state_dict, parameter_hashes, pollutant_metrics,
    tie_shared_parameters, unique_parameters, verify_private_parameters_distinct,
)


class STAEformerTrainer(BaseSpatiotemporalTrainer):
    model_key = 'staeformer'
    display_name = 'STAEformer-Transfer'
    status = 'supported_multisource_pretrain_finetune'
    official_aux_losses = []
    future_covariates_used = False

    def _make_model(self, nodes):
        return STAEformerAdapter(nodes, len(self.protocol.features), self.protocol.var_dim, self.protocol.lag, self.protocol.pre_len).to(self.device)

    def build_source_models(self):
        self.source_models = {city: self._make_model(bundle['data'].shape[1]) for city, bundle in self.source_bundles.items()}
        self.canonical_city = list(self.source_models)[0]
        self.official_source_file = self.source_models[self.canonical_city].official_source_file

    def identify_parameter_groups(self):
        self.parameter_policy = classify_parameters(self.model_key, self.source_models[self.canonical_city], strict_unclassified=True)
        self.shared_parameter_names = self.parameter_policy['shared_parameters']
        self.private_parameter_names = self.parameter_policy['city_specific_parameters']
        self.logger.log('[Parameters] shared=' + str(len(self.shared_parameter_names)) + ' city_private=' + str(self.private_parameter_names))

    def tie_source_shared_parameters(self):
        canonical = self.source_models[self.canonical_city]
        tie_shared_parameters(canonical, self.source_models, self.shared_parameter_names)
        verify_private_parameters_distinct(self.source_models, self.private_parameter_names)

    def _prediction_loss(self, model, batch):
        out = model(batch)
        pred_real = self.inverse_pollutants(out['prediction'], self._batch_scaler(batch))
        target_real = self.inverse_pollutants(batch['target'], self._batch_scaler(batch))
        return torch.nn.functional.huber_loss(pred_real, target_real, delta=self.protocol.huber_delta, reduction='none'), out

    def _batch_scaler(self, batch):
        city = batch['city_name']
        if city == self.protocol.target_city:
            return self.target_bundle['scaler']
        return self.source_bundles[city]['scaler']

    def _train_batch(self, model, batch, optimizer):
        batch = self.batch_to_device(batch)
        optimizer.zero_grad(set_to_none=True)
        raw, out = self._prediction_loss(model, batch)
        valid = batch['station_mask'].view(batch['station_mask'].shape[0], batch['station_mask'].shape[1], 1, 1).to(raw)
        loss = (raw * valid).sum() / (valid.sum().clamp_min(1.0) * self.protocol.var_dim * self.protocol.pre_len)
        loss.backward()
        if not finite_gradients(model):
            raise FloatingPointError('Non-finite STAEformer gradient')
        torch.nn.utils.clip_grad_norm_(unique_parameters([model]), 5.0)
        optimizer.step()
        return float(loss.detach().cpu())

    @torch.no_grad()
    def _validate_loader(self, model, loader, max_batches=0):
        model.eval()
        total = 0.0
        count = 0
        for _, batch in _loader_iter(loader, max_batches):
            batch = self.batch_to_device(batch)
            out = model(batch)
            pred_real = self.inverse_pollutants(out['prediction'], self._batch_scaler(batch))
            target_real = self.inverse_pollutants(batch['target'], self._batch_scaler(batch))
            mae = _real_mae(pred_real, target_real, batch['station_mask'])
            valid_count = self.valid_element_count(batch)
            total += float(mae.cpu()) * valid_count
            count += valid_count
        model.train()
        return total / max(count, 1), count

    def _make_pretrain_optimizer(self):
        params = unique_parameters(list(self.source_models.values()))
        if len(params) != len({id(p) for p in params}):
            raise AssertionError('Duplicate parameter object in pretrain optimizer')
        self.pretrain_optimizer = torch.optim.Adam(params, lr=0.001, weight_decay=0.0005, eps=1e-8)
        self.pretrain_scheduler = torch.optim.lr_scheduler.MultiStepLR(self.pretrain_optimizer, milestones=[15, 30, 50], gamma=0.1)

    def pretrain_sources(self):
        self._make_pretrain_optimizer()
        best = float('inf')
        patience = 0
        epochs = _epoch_limit(self, self.protocol.pretrain_epochs)
        for epoch in range(1, epochs + 1):
            train_losses = []
            for _, batch in _loader_iter(self.loaders['source_train'], _max_batches(self.args, 'pretrain_max_batches')):
                self.source_models[batch['city_name']].train()
                train_losses.append(self._train_batch(self.source_models[batch['city_name']], batch, self.pretrain_optimizer))
            self.pretrain_scheduler.step()
            city_vals = {}
            total = 0.0
            count = 0
            for city, loader in self.loaders['source_val_by_city'].items():
                val, n = self._validate_loader(self.source_models[city], loader, _max_batches(self.args, 'val_max_batches'))
                city_vals[city] = val
                total += val * n
                count += n
            aggregate = total / max(count, 1)
            train_loss = sum(train_losses) / len(train_losses) if train_losses else float('nan')
            is_best = aggregate < best - 1e-8
            if is_best:
                best = aggregate
                patience = 0
                self.best_pretrain_epoch = epoch
                self.best_source_val_mae = best
                self._save_pretrain_checkpoint(epoch, best)
            else:
                patience += 1
            self.actual_pretrain_epochs = epoch
            self.append_history(
                stage='pretrain', epoch=epoch, train_loss=train_loss, validation_loss=aggregate,
                learning_rate=self.pretrain_optimizer.param_groups[0]['lr'], is_best=is_best,
                early_stop_counter=patience, source_val_aggregate=aggregate,
                **{f'source_val_{c}': v for c, v in city_vals.items()},
            )
            self.logger.log(f'[Pretrain] epoch={epoch} source_val_aggregate={aggregate:.6f} city_vals={city_vals}')
            if patience >= self.protocol.early_stop_patience:
                break

    def _save_pretrain_checkpoint(self, epoch, best):
        canonical = self.source_models[self.canonical_city]
        private = {city: extract_city_private_state_dict(model, self.private_parameter_names) for city, model in self.source_models.items()}
        torch.save({
            'shared_state_dict': extract_shared_state_dict(canonical, self.shared_parameter_names),
            'city_private_state_dicts': private,
            'optimizer_state_dict': self.pretrain_optimizer.state_dict(),
            'scheduler_state_dict': self.pretrain_scheduler.state_dict(),
            'best_epoch': epoch,
            'best_source_val_loss': best,
            'args': vars(self.args),
            'parameter_policy': self.parameter_policy,
        }, self.run_dir / 'pretrain_best_model.pth')

    def load_best_pretrain_checkpoint(self):
        self.pretrain_checkpoint = torch.load(self.run_dir / 'pretrain_best_model.pth', map_location=self.device, weights_only=False)

    def build_target_model(self):
        self.target_model = self._make_model(self.target_bundle['data'].shape[1])

    def transfer_to_target(self):
        before_private = parameter_hashes(self.target_model, self.private_parameter_names)
        report = load_shared_state_dict(self.target_model, self.pretrain_checkpoint['shared_state_dict'])
        after_private = parameter_hashes(self.target_model, self.private_parameter_names)
        if before_private != after_private:
            raise AssertionError('Target city private parameters changed while loading shared parameters')
        report.update({
            'shared_parameters': self.shared_parameter_names,
            'city_specific_parameters': self.private_parameter_names,
            'buffers_not_shared': self.parameter_policy['buffers_not_shared'],
            'unclassified_parameters': self.parameter_policy['unclassified_parameters'],
            'shape_mismatch_parameters': self.parameter_policy['shape_mismatch_parameters'],
            'city_specific_parameter_count': int(sum(dict(self.target_model.named_parameters())[n].numel() for n in self.private_parameter_names)),
        })
        return report

    def finetune_target(self):
        params = list(self.target_model.parameters())
        if self.args.finetune_trainable == 'shared_only':
            private = set(self.private_parameter_names)
            for name, p in self.target_model.named_parameters():
                p.requires_grad = name not in private
            params = [p for p in self.target_model.parameters() if p.requires_grad]
        self.ft_optimizer = torch.optim.Adam(params, lr=0.001, weight_decay=0.0005, eps=1e-8)
        self.ft_scheduler = torch.optim.lr_scheduler.MultiStepLR(self.ft_optimizer, milestones=[15, 30, 50], gamma=0.1)
        best = float('inf')
        patience = 0
        epochs = _epoch_limit(self, self.protocol.finetune_epochs)
        for epoch in range(1, epochs + 1):
            self.target_model.train()
            train_losses = []
            for _, batch in _loader_iter(self.loaders['target_train'], _max_batches(self.args, 'finetune_max_batches')):
                train_losses.append(self._train_batch(self.target_model, batch, self.ft_optimizer))
            self.ft_scheduler.step()
            val, _ = self._validate_loader(self.target_model, self.loaders['target_val'], _max_batches(self.args, 'val_max_batches'))
            train_loss = sum(train_losses) / len(train_losses) if train_losses else float('nan')
            is_best = val < best - 1e-8
            if is_best:
                best = val
                patience = 0
                self.best_finetune_epoch = epoch
                self.best_target_val_mae = best
                torch.save({'model_state_dict': self.target_model.state_dict(), 'best_epoch': epoch, 'best_target_val_mae': best}, self.run_dir / 'finetune_best_model.pth')
            else:
                patience += 1
            self.actual_finetune_epochs = epoch
            self.append_history(
                stage='finetune', epoch=epoch, train_loss=train_loss, validation_loss=val,
                learning_rate=self.ft_optimizer.param_groups[0]['lr'], is_best=is_best,
                early_stop_counter=patience, target_val_mae=val,
            )
            self.logger.log(f'[Finetune] epoch={epoch} target_val_mae={val:.6f}')
            if patience >= self.protocol.early_stop_patience:
                break

    def load_best_finetune_checkpoint(self):
        ckpt = torch.load(self.run_dir / 'finetune_best_model.pth', map_location=self.device, weights_only=False)
        self.target_model.load_state_dict(ckpt['model_state_dict'])

    def model_metadata_extra(self):
        return {
            'optimizer': 'Adam',
            'scheduler': 'MultiStepLR',
            'training_loss_protocol': 'real_scale_masked_huber',
            'raw_feature_count': len(self.protocol.features),
            'official_model_input_dim': len(self.protocol.features) + 2,
            'input_adapter': 'all_raw_features_plus_tod_dow',
            'huber_delta': self.protocol.huber_delta,
            'num_layers': 2,
            'use_spatial_embedding': True,
            'use_adaptive_embedding': True,
        }

    @torch.no_grad()
    def evaluate_target(self):
        self.target_model.eval()
        pred_chunks, target_chunks, mask_chunks, timestamps = [], [], [], []
        for _, batch in _loader_iter(self.loaders['target_test'], _max_batches(self.args, 'test_max_batches')):
            batch = self.batch_to_device(batch)
            out = self.target_model(batch)
            pred_real = self.inverse_pollutants(out['prediction'], self.target_bundle['scaler'])
            target_real = self.inverse_pollutants(batch['target'], self.target_bundle['scaler'])
            pred_chunks.append(pred_real.cpu().numpy())
            target_chunks.append(target_real.cpu().numpy())
            mask_chunks.append(batch['station_mask'].cpu().numpy())
            timestamps.extend(batch['future_timestamps'])
        pred = __import__('numpy').concatenate(pred_chunks, axis=0)
        target = __import__('numpy').concatenate(target_chunks, axis=0)
        mask = __import__('numpy').concatenate(mask_chunks, axis=0)
        _save_predictions_npz(self.run_dir / 'predictions.npz', pred_chunks, target_chunks, mask_chunks, timestamps, self.target_bundle['station_order'])
        return pollutant_metrics(pred, target, mask, list(self.protocol.pollutants))
