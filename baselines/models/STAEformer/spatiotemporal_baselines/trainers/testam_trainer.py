import importlib
import torch

from spatiotemporal_baselines.adapters.testam_adapter import TESTAMAdapter
from spatiotemporal_baselines.adapters.utils import official_import_context
from spatiotemporal_baselines.official_integrity import load_manifest, ensure_source
from spatiotemporal_baselines.core.trainer_base import BaseSpatiotemporalTrainer
from spatiotemporal_baselines.trainers._transfer_utils import (
    _epoch_limit, _loader_iter, _max_batches, _real_mae, _save_predictions_npz,
    classify_parameters, extract_city_private_state_dict, extract_shared_state_dict,
    finite_gradients, load_shared_state_dict, parameter_hashes, pollutant_metrics,
    tie_shared_parameters, unique_parameters, verify_private_parameters_distinct,
)


def _official_scheduler(optimizer, hidden_size=32, n_warmup_steps=4000, lr_mul=1.0):
    row = next(r for r in load_manifest() if r['model'] == 'TESTAM')
    root = ensure_source(row)
    with official_import_context(root):
        util = importlib.import_module('util')
        cls = getattr(util, 'CosineWarmupScheduler')
    return cls(optimizer, d_model=hidden_size, n_warmup_steps=n_warmup_steps, lr_mul=lr_mul)


class _FixedLRScheduler:
    def __init__(self, optimizer):
        self.optimizer = optimizer

    def zero_grad(self):
        self.optimizer.zero_grad()

    def step_and_update_lr(self):
        self.optimizer.step()


def _optional_lr_override(args, name):
    value = float(getattr(args, name, 0.0) or 0.0)
    if value <= 0.0:
        return None
    return value


def official_testam_masked_mae(prediction: torch.Tensor, target: torch.Tensor, threshold: float = 0.0, reduce: bool = False) -> torch.Tensor:
    """
    Adapter-side equivalent of official TESTAM util.masked_mae for threshold=0.0.

    The mask is based on real-scale target values and is normalized by the mask
    mean, matching the official TESTAM implementation.
    """
    mask = (target > threshold).to(device=prediction.device, dtype=prediction.dtype)
    mask_mean = mask.mean()
    if not torch.isfinite(mask_mean):
        raise FloatingPointError('TESTAM masked MAE mask mean is not finite.')
    if mask_mean <= 0:
        zero_loss = prediction * 0.0
        return zero_loss.sum() if reduce else zero_loss
    mask = mask / mask_mean
    loss = torch.abs(prediction - target) * mask
    loss = torch.where(torch.isfinite(loss), loss, torch.zeros_like(loss))
    return loss.mean() if reduce else loss


class TESTAMOfficialLoss:
    def __init__(self, threshold=0.0, quantile=0.7, is_quantile=False, use_uncertainty=False, warmup_epoch=0):
        self.threshold = float(threshold)
        self.quantile = float(quantile)
        self.is_quantile = bool(is_quantile)
        self.use_uncertainty = bool(use_uncertainty)
        self.warmup_epoch = int(warmup_epoch)

    def __call__(self, prediction_real, gate, individual_outputs_real, target_real, cur_epoch):
        target_expert_real = target_real.permute(0, 1, 3, 2).unsqueeze(-1).expand_as(individual_outputs_real)
        individual_loss = official_testam_masked_mae(
            individual_outputs_real,
            target_expert_real,
            threshold=self.threshold,
            reduce=False,
        )
        if self.is_quantile:
            prediction_element_loss = official_testam_masked_mae(
                prediction_real,
                target_real,
                threshold=self.threshold,
                reduce=False,
            ).permute(0, 1, 3, 2)
            worst_label, best_label = self.get_quantile_label(prediction_element_loss, gate, target_real)
        else:
            worst_label, best_label = self.get_label(individual_loss, gate, target_real)
        if self.use_uncertainty:
            uncertainty = self.get_uncertainty(target_real.permute(0, 1, 3, 2)).unsqueeze(-1)
        else:
            uncertainty = torch.ones_like(gate)
        worst = -0.5 * worst_label * torch.log(gate) * (2 - uncertainty)
        best = -0.5 * best_label * torch.log(gate) * uncertainty
        individual_mean = individual_loss.mean()
        worst_mean = worst.mean()
        best_mean = best.mean()
        total = individual_mean if cur_epoch <= self.warmup_epoch else individual_mean + worst_mean + best_mean
        return {
            'individual_expert_loss': individual_mean,
            'worst_avoidance_loss': worst_mean,
            'best_choice_loss': best_mean,
            'total_loss': total,
            'warmup_total': individual_mean,
            'non_warmup_total': individual_mean + worst_mean + best_mean,
            'warmup_active': prediction_real.new_tensor(float(cur_epoch <= self.warmup_epoch)),
            'worst_label': worst_label,
            'best_label': best_label,
            'individual_loss': individual_loss,
        }

    def get_label(self, individual_loss, gate, real):
        empty_val = (real.permute(0, 1, 3, 2).unsqueeze(-1).expand_as(gate)) <= self.threshold
        max_error = individual_loss.argmax(dim=-1, keepdim=True)
        cur_expert = gate.argmax(dim=-1, keepdim=True)
        incorrect = max_error == cur_expert
        selected = torch.zeros_like(gate).scatter(-1, cur_expert, 1.0)
        scaling = torch.ones_like(gate) * individual_loss
        scaling = scaling.scatter(-1, max_error, 0.0)
        scaling = scaling / (scaling.sum(dim=-1, keepdim=True) + 1e-8) * (1 - selected)
        worst = torch.where(incorrect, scaling, selected)
        worst = torch.where(empty_val, torch.zeros_like(gate), worst).detach()
        min_error = individual_loss.argmin(dim=-1, keepdim=True)
        correct = min_error == cur_expert
        best_scaling = torch.zeros_like(gate).scatter(-1, min_error, 1.0)
        best = torch.where(correct, selected, best_scaling)
        best = torch.where(empty_val, torch.zeros_like(gate), best).detach()
        return worst, best

    def get_quantile_label(self, gated_loss, gate, real):
        gated_loss = gated_loss.unsqueeze(-1)
        real_btnv = real.permute(0, 1, 3, 2).unsqueeze(-1)
        max_q = gated_loss.quantile(self.quantile)
        min_q = gated_loss.quantile(1 - self.quantile)
        incorrect = (gated_loss > max_q).expand_as(gate)
        correct = ((gated_loss < min_q) & (real_btnv > self.threshold)).expand_as(gate)
        cur_expert = gate.argmax(dim=-1, keepdim=True)
        not_chosen = gate.topk(dim=-1, k=2, largest=False).indices
        selected = torch.zeros_like(gate).scatter(-1, cur_expert, 1.0)
        scaling = torch.zeros_like(gate).scatter(-1, not_chosen, 0.5)
        worst = selected.clone()
        worst[incorrect] = scaling[incorrect]
        best = torch.zeros_like(gate).scatter(-1, cur_expert, 1.0) * correct
        return worst.detach(), best.detach()

    def get_uncertainty(self, x):
        vals = x.clone()
        vals[vals <= self.threshold] = float('nan')
        diff = vals[:, :, 1:] - vals[:, :, :-1]
        mean = torch.nanmean(diff, dim=2, keepdim=True)
        std = torch.sqrt(torch.nanmean((diff - mean).abs().pow(2), dim=2, keepdim=True) + 1e-6)
        score = torch.nanmean(diff.abs(), dim=2, keepdim=True) / (std + 1e-6)
        score = torch.nan_to_num(score, nan=0.0)
        return torch.ones_like(score) * (score < score.quantile(self.quantile))


class TESTAMTrainer(BaseSpatiotemporalTrainer):
    model_key = 'testam'
    display_name = 'TESTAM-Transfer'
    status = 'supported_multisource_pretrain_finetune'
    official_aux_losses = ['individual_expert_loss', 'worst_avoidance_loss', 'best_choice_loss']
    future_covariates_used = False

    def _make_model(self, nodes):
        return TESTAMAdapter(nodes, len(self.protocol.features), self.protocol.var_dim, self.protocol.lag, self.protocol.pre_len).to(self.device)

    def build_source_models(self):
        self.source_models = {city: self._make_model(bundle['data'].shape[1]) for city, bundle in self.source_bundles.items()}
        self.canonical_city = list(self.source_models)[0]
        self.official_source_file = self.source_models[self.canonical_city].official_source_file

    def identify_parameter_groups(self):
        self.parameter_policy = classify_parameters(self.model_key, self.source_models[self.canonical_city], strict_unclassified=True)
        self.shared_parameter_names = self.parameter_policy['shared_parameters']
        self.private_parameter_names = self.parameter_policy['city_specific_parameters']
        self.loss_engine = TESTAMOfficialLoss(
            quantile=self.args.testam_quantile,
            is_quantile=self.args.testam_use_quantile,
            use_uncertainty=self.args.testam_use_uncertainty,
            warmup_epoch=self.args.testam_warmup_epoch,
        )
        self.logger.log('[Parameters] shared=' + str(len(self.shared_parameter_names)) + ' city_private=' + str(self.private_parameter_names))

    def tie_source_shared_parameters(self):
        tie_shared_parameters(self.source_models[self.canonical_city], self.source_models, self.shared_parameter_names)
        verify_private_parameters_distinct(self.source_models, self.private_parameter_names)

    def _batch_scaler(self, batch):
        city = batch['city_name']
        if city == self.protocol.target_city:
            return self.target_bundle['scaler']
        return self.source_bundles[city]['scaler']

    def _inverse_individual(self, individual, scaler):
        mean = torch.tensor(scaler.mean[:self.protocol.var_dim], dtype=torch.float32, device=individual.device).view(1, 1, 1, self.protocol.var_dim, 1)
        std = torch.tensor(scaler.std[:self.protocol.var_dim], dtype=torch.float32, device=individual.device).view(1, 1, 1, self.protocol.var_dim, 1)
        return individual * std + mean

    def _train_batch(self, model, batch, scheduler, epoch):
        batch = self.batch_to_device(batch)
        scheduler.zero_grad()
        out = model(batch, gate_out=True)
        scaler = self._batch_scaler(batch)
        pred_real = self.inverse_pollutants(out['prediction'], scaler)
        target_real = self.inverse_pollutants(batch['target'], scaler)
        individual_real = self._inverse_individual(out['individual_outputs'], scaler)
        terms = self.loss_engine(pred_real, out['gate'], individual_real, target_real, epoch)
        loss = terms['total_loss']
        if self.args.testam_add_final_prediction_loss:
            loss = loss + _real_mae(pred_real, target_real, batch['station_mask'])
        loss.backward()
        if not finite_gradients(model):
            raise FloatingPointError('Non-finite TESTAM gradient')
        torch.nn.utils.clip_grad_norm_(unique_parameters([model]), 5.0)
        scheduler.step_and_update_lr()
        metrics = {k: float(v.detach().cpu()) for k, v in terms.items() if (k.endswith('loss') or k.endswith('total')) and torch.is_tensor(v) and v.ndim == 0}
        metrics['warmup_active'] = float(terms['warmup_active'].detach().cpu())
        return metrics

    @torch.no_grad()
    def _validate_loader(self, model, loader, max_batches=0):
        model.eval()
        total = 0.0
        count = 0
        for _, batch in _loader_iter(loader, max_batches):
            batch = self.batch_to_device(batch)
            out = model(batch, gate_out=False)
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
        override = _optional_lr_override(self.args, 'pretrain_learning_rate')
        self.pretrain_optimizer = torch.optim.Adam(params, lr=override or 1e-3, betas=(0.9, 0.98), eps=1e-9)
        if override is None:
            self.pretrain_scheduler = _official_scheduler(self.pretrain_optimizer, hidden_size=32, n_warmup_steps=self.args.testam_warmup_steps, lr_mul=self.args.testam_lr_mul)
            self.testam_pretrain_lr_protocol = 'official_cosine_warmup'
        else:
            self.pretrain_scheduler = _FixedLRScheduler(self.pretrain_optimizer)
            self.testam_pretrain_lr_protocol = 'fixed_cli_override'
        self.testam_pretrain_learning_rate = float(self.pretrain_optimizer.param_groups[0]['lr'])
        self.logger.log(
            '[TESTAM Optimizer] stage=pretrain '
            f"lr={self.testam_pretrain_learning_rate} "
            f"protocol={self.testam_pretrain_lr_protocol}"
        )

    def pretrain_sources(self):
        self._make_pretrain_optimizer()
        best = float('inf')
        patience = 0
        epochs = _epoch_limit(self, self.protocol.pretrain_epochs)
        for epoch in range(1, epochs + 1):
            train_terms = []
            for _, batch in _loader_iter(self.loaders['source_train'], _max_batches(self.args, 'pretrain_max_batches')):
                self.source_models[batch['city_name']].train()
                train_terms.append(self._train_batch(self.source_models[batch['city_name']], batch, self.pretrain_scheduler, epoch))
            city_vals = {}
            total = 0.0
            count = 0
            for city, loader in self.loaders['source_val_by_city'].items():
                val, n = self._validate_loader(self.source_models[city], loader, _max_batches(self.args, 'val_max_batches'))
                city_vals[city] = val
                total += val * n
                count += n
            aggregate = total / max(count, 1)
            train_avg = self._average_train_terms(train_terms)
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
                stage='pretrain', epoch=epoch, train_loss=train_avg.get('total_loss', float('nan')),
                validation_loss=aggregate, learning_rate=self.pretrain_optimizer.param_groups[0]['lr'],
                is_best=is_best, early_stop_counter=patience, source_val_aggregate=aggregate,
                **{f'source_val_{c}': v for c, v in city_vals.items()}, **train_avg,
            )
            self.logger.log(f'[Pretrain] epoch={epoch} source_val_aggregate={aggregate:.6f} city_vals={city_vals}')
            if patience >= self.protocol.early_stop_patience:
                break

    def _average_train_terms(self, train_terms):
        if not train_terms:
            return {}
        keys = sorted({key for item in train_terms for key in item})
        return {key: sum(float(item.get(key, 0.0)) for item in train_terms) / len(train_terms) for key in keys}

    def _save_pretrain_checkpoint(self, epoch, best):
        canonical = self.source_models[self.canonical_city]
        torch.save({
            'shared_state_dict': extract_shared_state_dict(canonical, self.shared_parameter_names),
            'city_private_state_dicts': {city: extract_city_private_state_dict(model, self.private_parameter_names) for city, model in self.source_models.items()},
            'optimizer_state_dict': self.pretrain_optimizer.state_dict(),
            'scheduler_state_dict': {
                'lr_mul': getattr(self.pretrain_scheduler, 'lr_mul', None),
                'd_model': getattr(self.pretrain_scheduler, 'd_model', None),
                'n_warmup_steps': getattr(self.pretrain_scheduler, 'n_warmup_steps', None),
                'n_periodic_steps': getattr(self.pretrain_scheduler, 'n_periodic_steps', None),
                'n_steps': getattr(self.pretrain_scheduler, 'n_steps', None),
            },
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
        override = _optional_lr_override(self.args, 'finetune_learning_rate')
        self.ft_optimizer = torch.optim.Adam(params, lr=override or 1e-3, betas=(0.9, 0.98), eps=1e-9)
        if override is None:
            self.ft_scheduler = _official_scheduler(self.ft_optimizer, hidden_size=32, n_warmup_steps=self.args.testam_warmup_steps, lr_mul=self.args.testam_lr_mul)
            self.testam_finetune_lr_protocol = 'official_cosine_warmup'
        else:
            self.ft_scheduler = _FixedLRScheduler(self.ft_optimizer)
            self.testam_finetune_lr_protocol = 'fixed_cli_override'
        self.testam_finetune_learning_rate = float(self.ft_optimizer.param_groups[0]['lr'])
        self.logger.log(
            '[TESTAM Optimizer] stage=finetune '
            f"lr={self.testam_finetune_learning_rate} "
            f"protocol={self.testam_finetune_lr_protocol}"
        )
        best = float('inf')
        patience = 0
        epochs = _epoch_limit(self, self.protocol.finetune_epochs)
        for epoch in range(1, epochs + 1):
            train_terms = []
            for _, batch in _loader_iter(self.loaders['target_train'], _max_batches(self.args, 'finetune_max_batches')):
                self.target_model.train()
                train_terms.append(self._train_batch(self.target_model, batch, self.ft_scheduler, epoch))
            val, _ = self._validate_loader(self.target_model, self.loaders['target_val'], _max_batches(self.args, 'val_max_batches'))
            train_avg = self._average_train_terms(train_terms)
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
                stage='finetune', epoch=epoch, train_loss=train_avg.get('total_loss', float('nan')),
                validation_loss=val, learning_rate=self.ft_optimizer.param_groups[0]['lr'],
                is_best=is_best, early_stop_counter=patience, target_val_mae=val, **train_avg,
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
            'scheduler': 'CosineWarmupScheduler',
            'training_loss_protocol': 'official_testam_masked_mae_plus_gate_losses',
            'time_index_encoding': 'local_hour_divided_by_24',
            'testam_warmup_steps': int(self.args.testam_warmup_steps),
            'testam_scheduler': 'CosineWarmupScheduler',
            'testam_optimizer': 'Adam',
            'testam_optimizer_betas': [0.9, 0.98],
            'testam_optimizer_eps': 1e-9,
            'pretrain_learning_rate': float(getattr(self, 'testam_pretrain_learning_rate', _optional_lr_override(self.args, 'pretrain_learning_rate') or 1e-3)),
            'finetune_learning_rate': float(getattr(self, 'testam_finetune_learning_rate', _optional_lr_override(self.args, 'finetune_learning_rate') or 1e-3)),
            'testam_pretrain_lr_protocol': getattr(self, 'testam_pretrain_lr_protocol', 'official_cosine_warmup'),
            'testam_finetune_lr_protocol': getattr(self, 'testam_finetune_lr_protocol', 'official_cosine_warmup'),
            'testam_add_final_prediction_loss': bool(self.args.testam_add_final_prediction_loss),
            'testam_quantile_enabled': bool(self.args.testam_use_quantile),
            'testam_uncertainty_enabled': bool(self.args.testam_use_uncertainty),
            'official_masked_mae': True,
        }

    @torch.no_grad()
    def evaluate_target(self):
        self.target_model.eval()
        pred_chunks, target_chunks, mask_chunks, timestamps = [], [], [], []
        for _, batch in _loader_iter(self.loaders['target_test'], _max_batches(self.args, 'test_max_batches')):
            batch = self.batch_to_device(batch)
            out = self.target_model(batch, gate_out=False)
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
