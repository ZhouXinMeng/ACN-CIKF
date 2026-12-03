import csv
import json
import random
import traceback

import numpy as np
import torch

from Airformer.adapters.airformer_adapter import AirFormerAdapter
from Airformer.core.city_batch_sampler import MultiCityRoundRobinLoader
from Airformer.core.city_loader import (
    AirFormerWindowDataset,
    fit_source_global_scaler,
    inverse_pollutants_tensor,
    load_city_arrays,
    make_loader,
)
from Airformer.core.checkpoint import load_checkpoint
from Airformer.core.data_protocol import STATUS_SUPPORTED
from Airformer.core.logger import EarlyStopping, TrainLogger
from Airformer.core.losses import finite_gradients
from Airformer.core.metrics import pollutant_metrics, write_summary
from Airformer.core.parameter_transfer import (
    artifact_hash,
    classify_airformer_parameters,
    extract_shared_state_dict,
    load_shared_state_dict,
)
from Airformer.core.shared_parameter_manager import tie_shared_parameters, unique_parameters
from Airformer.core.trainer_base import BaseAirFormerTrainer
from Airformer.official_integrity import check_official_integrity
from Airformer.preprocess.audit_official_contract import audit_contract
from Airformer.trainers.airformer_official_loss import AirFormerOfficialLoss, AirFormerOfficialLossConfig
from canonical_mainmodel_runtime import save_runtime_protocol_evidence, validate_protocol_hash
from phase5_canonical_artifacts import write_checkpoint_info, write_checkpoint_reload_report, write_metric_artifacts


class AirFormerTrainer(BaseAirFormerTrainer):
    status = STATUS_SUPPORTED
    display_name = "AirFormer-Adapted"

    def _cities(self):
        return [city.strip() for city in self.args.source_cities.split(",") if city.strip()]

    def _epochs(self, requested):
        return self.args.max_epochs_override if self.args.max_epochs_override > 0 else requested

    def _set_seed(self):
        random.seed(self.args.seed)
        np.random.seed(self.args.seed)
        torch.manual_seed(self.args.seed)

    def _device(self):
        if self.args.device == "cuda" and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(self.args.device)

    @property
    def protocol(self):
        from Airformer.core.data_protocol import AirFormerProtocol

        return AirFormerProtocol(
            lag=self.args.lag,
            pre_len=self.args.pre_len,
            batch_size=self.args.batch_size,
            ft_batch_size=self.args.ft_batch_size,
            seed=self.args.seed,
            normalization=self.args.normalization,
        )

    def _prepare_data(self):
        source_cities = self._cities()
        all_cities = source_cities + [self.args.target_city]
        arrays = {
            city: load_city_arrays(
                city,
                dartboard=self.args.dartboard,
                weather_category_mode=self.args.weather_category_mode,
                timestamp_semantics=self.args.timestamp_semantics,
                force_rebuild=self.args.force_rebuild_cache,
            )
            for city in all_cities
        }
        scaler = fit_source_global_scaler({city: arrays[city] for city in source_cities}, self.protocol)
        datasets = {}
        for city, city_arrays in arrays.items():
            for split in ("train", "val", "test"):
                datasets[(city, split)] = AirFormerWindowDataset(
                    city_arrays,
                    scaler,
                    split,
                    self.protocol,
                    allow_history_cross_split=self.args.allow_history_cross_split,
                )
        return arrays, scaler, datasets

    def _build_model(self, city, arrays, device):
        return AirFormerAdapter(
            arrays[city]["artifact_dir"],
            device=device,
            seq_len=self.args.lag,
            horizon=self.args.pre_len,
            output_dim=4,
        )

    def _move_batch(self, batch, device):
        return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}

    def _limit(self, loader, max_batches):
        for i, batch in enumerate(loader):
            if max_batches and i >= max_batches:
                break
            yield batch

    def _loss_terms(self, loss_fn, out, batch, scaler):
        return loss_fn(
            out["prediction"],
            batch["target"],
            out["reconstruction"],
            batch["history_input"],
            out["kl_loss"],
            scaler=scaler,
            target_mask=batch["target_mask"],
            history_observation_mask=batch["history_observation_mask"],
        )

    def _train_epoch(self, models, loader, optimizer, loss_fn, scaler, device, max_batches=0):
        for model in models.values():
            model.train()
        sums = {}
        steps = 0
        for batch in self._limit(loader, max_batches):
            city = batch["city_name"][0] if isinstance(batch["city_name"], (list, tuple)) else batch["city_name"]
            model = models[city]
            batch = self._move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            out = model(batch)
            terms = self._loss_terms(loss_fn, out, batch, scaler)
            terms["total_loss"].backward()
            if not finite_gradients(model):
                raise FloatingPointError("AirFormer gradient contains NaN/Inf.")
            torch.nn.utils.clip_grad_norm_(unique_parameters([model]), 5.0)
            optimizer.step()
            steps += 1
            for key, value in terms.items():
                if key == "valid_prediction_count":
                    continue
                sums[key] = sums.get(key, 0.0) + float(value.detach().cpu())
        if steps == 0:
            return {"total_loss": float("nan")}
        return {key: value / steps for key, value in sums.items()}

    @torch.no_grad()
    def _validate(self, model, loader, loss_fn, scaler, device, max_batches=0):
        model.eval()
        weighted = {"prediction": 0.0, "total": 0.0, "reconstruction": 0.0, "kl": 0.0}
        valid_count = 0.0
        for batch in self._limit(loader, max_batches):
            batch = self._move_batch(batch, device)
            out = model(batch)
            terms = self._loss_terms(loss_fn, out, batch, scaler)
            count = float(terms["valid_prediction_count"].detach().cpu().item())
            if count <= 0:
                continue
            valid_count += count
            weighted["prediction"] += float(terms["prediction_loss_real_scale"].detach().cpu()) * count
            weighted["total"] += float(terms["total_loss"].detach().cpu()) * count
            weighted["reconstruction"] += float(terms["reconstruction_loss_normalized_scale"].detach().cpu()) * count
            weighted["kl"] += float(terms["kl_loss"].detach().cpu()) * count
        if valid_count <= 0:
            return {
                "prediction_mae": float("inf"),
                "total_objective": float("inf"),
                "reconstruction_loss": float("inf"),
                "kl_loss": float("inf"),
                "valid_count": 0,
            }
        return {
            "prediction_mae": weighted["prediction"] / valid_count,
            "total_objective": weighted["total"] / valid_count,
            "reconstruction_loss": weighted["reconstruction"] / valid_count,
            "kl_loss": weighted["kl"] / valid_count,
            "valid_count": int(valid_count),
        }

    def _rng_state(self):
        return {
            "torch": torch.get_rng_state(),
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        }

    def _artifact_hashes(self, model):
        return {
            "assignment": artifact_hash(model.assignment),
            "mask": artifact_hash(model.mask.astype(np.uint8)),
            "region_index": artifact_hash(model.region_index),
        }

    def _city_private_buffer_state_dicts(self, models, policy):
        result = {}
        for city, model in models.items():
            buffers = dict(model.named_buffers())
            result[city] = {name: buffers[name].detach().cpu().clone() for name in policy["city_specific_buffers"] if name in buffers}
        return result

    def _save_pretrain(self, path, canonical, models, optimizer, scheduler, policy, epoch, score, early_counter, scaler):
        torch.save(
            {
                "shared_state_dict": extract_shared_state_dict(canonical, policy["shared_parameters"]),
                "city_private_parameter_state_dicts": {city: {} for city in models},
                "city_private_buffer_state_dicts": self._city_private_buffer_state_dicts(models, policy),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_epoch": epoch,
                "best_source_val_mae": score,
                "early_stop_counter": early_counter,
                "source_global_scaler": scaler.state_dict(),
                "fill_values": scaler.fill_values.tolist(),
                "artifact_hashes": {city: self._artifact_hashes(model) for city, model in models.items()},
                "rng_state": self._rng_state(),
                "parameter_policy": policy,
                "args": vars(self.args),
            },
            path,
        )

    def _save_finetune(self, path, model, optimizer, scheduler, epoch, score, early_counter):
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_epoch": epoch,
                "best_target_val_mae": score,
                "early_stop_counter": early_counter,
                "artifact_hashes": self._artifact_hashes(model),
                "rng_state": self._rng_state(),
                "args": vars(self.args),
            },
            path,
        )

    @torch.no_grad()
    def _evaluate_test(self, model, loader, scaler, device):
        model.eval()
        preds, tgts, masks, raw_ts, local_ts = [], [], [], [], []
        samples = max(1, int(self.args.eval_mc_samples))
        for batch in self._limit(loader, self.args.test_max_batches):
            batch = self._move_batch(batch, device)
            mc = []
            for _ in range(samples):
                mc.append(model(batch)["prediction"])
            pred_norm = torch.stack(mc, dim=0).mean(dim=0)
            pred = inverse_pollutants_tensor(pred_norm, scaler, 4, variable_dim=2).cpu().numpy()
            target = inverse_pollutants_tensor(batch["target"], scaler, 4, variable_dim=2).cpu().numpy()
            target_mask = batch["target_mask"].cpu().numpy()
            preds.append(pred)
            tgts.append(target)
            masks.append(target_mask)
            raw_ts.extend(batch["raw_future_timestamps"])
            local_ts.extend(batch["local_future_timestamps"])
        return (
            np.concatenate(preds, axis=0),
            np.concatenate(tgts, axis=0),
            np.concatenate(masks, axis=0),
            np.asarray(raw_ts, dtype=object),
            np.asarray(local_ts, dtype=object),
        )

    def run(self):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        logger = TrainLogger(self.run_dir / "train.log")
        try:
            return self._run_impl(logger)
        except Exception:
            logger.log("[Fatal Error]\n" + traceback.format_exc())
            raise
        finally:
            logger.close()

    def _run_impl(self, logger):
        self._set_seed()
        integrity_before = check_official_integrity()
        contract = audit_contract(write_files=True)
        device = self._device()
        arrays, scaler, datasets = self._prepare_data()
        source_cities = self._cities()
        loss_fn = AirFormerOfficialLoss(AirFormerOfficialLossConfig(reconstructed_feature_count=4))

        source_models = {city: self._build_model(city, arrays, device) for city in source_cities}
        canonical_city = source_cities[0]
        policy = classify_airformer_parameters(source_models[canonical_city])
        if policy["unclassified"] or policy["unclassified_buffers"] or policy["shape_mismatch"]:
            raise RuntimeError(f"AirFormer parameter classification failed: {policy}")
        tie_shared_parameters(
            source_models[canonical_city],
            {city: model for city, model in source_models.items() if city != canonical_city},
            policy["shared_parameters"],
        )
        shared_parameter_count = int(sum(dict(source_models[canonical_city].named_parameters())[name].numel() for name in policy["shared_parameters"]))
        city_specific_buffer_count = len(policy["city_specific_buffers"])
        optimizer = torch.optim.Adam(unique_parameters(source_models.values()), lr=5e-4)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[3, 6, 9], gamma=0.5)
        train_loaders = {city: make_loader(datasets[(city, "train")], self.args.batch_size, shuffle=True) for city in source_cities}
        pretrain_loader = MultiCityRoundRobinLoader(train_loaders)
        history = []
        pretrain_stop = EarlyStopping(self.args.early_stop_patience, self.args.early_stop_min_delta)
        actual_pretrain_epochs = 0
        for epoch in range(1, self._epochs(self.args.pretrain_epochs) + 1):
            actual_pretrain_epochs = epoch
            train_terms = self._train_epoch(source_models, pretrain_loader, optimizer, loss_fn, scaler, device, self.args.pretrain_max_batches)
            vals = {}
            for city in source_cities:
                vals[city] = self._validate(
                    source_models[city],
                    make_loader(datasets[(city, "val")], self.args.batch_size),
                    loss_fn,
                    scaler,
                    device,
                    self.args.val_max_batches,
                )
            total_count = sum(vals[c]["valid_count"] for c in source_cities)
            source_val = sum(vals[c]["prediction_mae"] * vals[c]["valid_count"] for c in source_cities) / max(total_count, 1)
            is_best = pretrain_stop.step(source_val, epoch)
            if is_best:
                self._save_pretrain(self.run_dir / "pretrain_best_model.pth", source_models[canonical_city], source_models, optimizer, scheduler, policy, epoch, source_val, pretrain_stop.counter, scaler)
            logger.log(f"[Pretrain] epoch={epoch} train_total_loss={train_terms.get('total_loss')} source_val_aggregate_mae={source_val} early_stop_counter={pretrain_stop.counter}")
            history.append({
                "stage": "pretrain",
                "epoch": epoch,
                "train_prediction_loss": train_terms.get("prediction_loss_real_scale"),
                "train_reconstruction_loss": train_terms.get("reconstruction_loss_normalized_scale"),
                "train_kl_loss": train_terms.get("kl_loss"),
                "train_total_loss": train_terms.get("total_loss"),
                "validation_prediction_mae": source_val,
                "validation_total_objective": sum(vals[c]["total_objective"] * vals[c]["valid_count"] for c in source_cities) / max(total_count, 1),
                "learning_rate": optimizer.param_groups[0]["lr"],
                "is_best": is_best,
                "early_stop_counter": pretrain_stop.counter,
                "source_val_yibin": vals.get("宜宾", {}).get("prediction_mae", ""),
                "source_val_london": vals.get("伦敦", {}).get("prediction_mae", ""),
                "source_val_wuhan": vals.get("武汉", {}).get("prediction_mae", ""),
                "source_val_aggregate": source_val,
            })
            scheduler.step()
            if pretrain_stop.stopped:
                logger.log(f"[Pretrain] early stopping at epoch={epoch}")
                break

        checkpoint = load_checkpoint(self.run_dir / "pretrain_best_model.pth", map_location=device)
        target_model = self._build_model(self.args.target_city, arrays, device)
        before_hashes = self._artifact_hashes(target_model)
        load_report = load_shared_state_dict(target_model, checkpoint["shared_state_dict"])
        after_hashes = self._artifact_hashes(target_model)
        if before_hashes != after_hashes:
            raise RuntimeError("Beijing city artifacts changed during parameter transfer.")
        ft_optimizer = torch.optim.Adam(target_model.parameters(), lr=5e-4)
        ft_scheduler = torch.optim.lr_scheduler.MultiStepLR(ft_optimizer, milestones=[3, 6, 9], gamma=0.5)
        finetune_stop = EarlyStopping(self.args.early_stop_patience, self.args.early_stop_min_delta)
        actual_finetune_epochs = 0
        for epoch in range(1, self._epochs(self.args.finetune_epochs) + 1):
            actual_finetune_epochs = epoch
            train_terms = self._train_epoch(
                {self.args.target_city: target_model},
                make_loader(datasets[(self.args.target_city, "train")], self.args.ft_batch_size, shuffle=True),
                ft_optimizer,
                loss_fn,
                scaler,
                device,
                self.args.finetune_max_batches,
            )
            val = self._validate(target_model, make_loader(datasets[(self.args.target_city, "val")], self.args.ft_batch_size), loss_fn, scaler, device, self.args.val_max_batches)
            is_best = finetune_stop.step(val["prediction_mae"], epoch)
            if is_best:
                self._save_finetune(self.run_dir / "finetune_best_model.pth", target_model, ft_optimizer, ft_scheduler, epoch, val["prediction_mae"], finetune_stop.counter)
            logger.log(f"[Finetune] epoch={epoch} train_total_loss={train_terms.get('total_loss')} target_val_mae={val['prediction_mae']} early_stop_counter={finetune_stop.counter}")
            history.append({
                "stage": "finetune",
                "epoch": epoch,
                "train_prediction_loss": train_terms.get("prediction_loss_real_scale"),
                "train_reconstruction_loss": train_terms.get("reconstruction_loss_normalized_scale"),
                "train_kl_loss": train_terms.get("kl_loss"),
                "train_total_loss": train_terms.get("total_loss"),
                "validation_prediction_mae": val["prediction_mae"],
                "validation_total_objective": val["total_objective"],
                "learning_rate": ft_optimizer.param_groups[0]["lr"],
                "is_best": is_best,
                "early_stop_counter": finetune_stop.counter,
            })
            ft_scheduler.step()
            if finetune_stop.stopped:
                logger.log(f"[Finetune] early stopping at epoch={epoch}")
                break

        ft_checkpoint = load_checkpoint(self.run_dir / "finetune_best_model.pth", map_location=device)
        target_model.load_state_dict(ft_checkpoint["model_state_dict"])
        pred, target, target_mask, raw_ts, local_ts = self._evaluate_test(target_model, make_loader(datasets[(self.args.target_city, "test")], self.args.ft_batch_size), scaler, device)
        pred_saved = np.transpose(pred, (0, 1, 3, 2))
        target_saved = np.transpose(target, (0, 1, 3, 2))
        mask_saved = np.transpose(target_mask, (0, 1, 3, 2))
        np.savez_compressed(
            self.run_dir / "predictions.npz",
            prediction=pred_saved,
            target=target_saved,
            target_mask=mask_saved,
            station_mask=np.ones((pred.shape[0], pred.shape[1]), dtype=np.float32),
            station_order=np.asarray(arrays[self.args.target_city]["station_order"], dtype=object),
            raw_timestamps=raw_ts,
            local_timestamps=local_ts,
            timestamps=local_ts,
            timestamps_future=local_ts,
        )
        rows = pollutant_metrics(pred, target, target_mask, ["PM2.5", "PM10", "O3", "NO2"])
        write_summary(self.run_dir / "aligned_summary.csv", {"run_tag": self.args.run_tag, "model": "airformer", "display_name": self.display_name}, rows)
        save_runtime_protocol_evidence(
            self.run_dir / "runtime_protocol_evidence.json",
            model="airformer",
            raw=arrays,
            scaler_fit_called=False,
            private_split_logic_called=False,
        )
        write_metric_artifacts(
            self.run_dir,
            pred_saved,
            target_saved,
            mask_saved,
            aligned_summary_path=self.run_dir / "aligned_summary.csv",
        )
        write_checkpoint_info(
            self.run_dir,
            {
                "pretrain_best_model": self.run_dir / "pretrain_best_model.pth",
                "finetune_best_model": self.run_dir / "finetune_best_model.pth",
            },
        )
        write_checkpoint_reload_report(
            self.run_dir,
            checkpoint_path=self.run_dir / "finetune_best_model.pth",
            loaded_before_test=True,
            details={"verification_scope": "finetune_best_model_loaded_before_test_evaluate"},
        )
        self._write_history(history)
        transfer_report = {
            "shared_parameters": policy["shared_parameters"],
            "city_specific_parameters": policy["city_specific_parameters"],
            "city_specific_buffers": policy["city_specific_buffers"],
            "unclassified_parameters": policy["unclassified"],
            "unclassified_buffers": policy["unclassified_buffers"],
            "shape_mismatch": policy["shape_mismatch"],
            "unexpected_keys": [],
            "loaded_shared_parameter_count": load_report["loaded_shared_parameter_count"],
            "beijing_artifact_hash_unchanged": before_hashes == after_hashes,
            "beijing_artifact_hash_before": before_hashes,
            "beijing_artifact_hash_after": after_hashes,
        }
        (self.run_dir / "transfer_report.json").write_text(json.dumps(transfer_report, ensure_ascii=False, indent=2), encoding="utf-8")
        metadata = self._metadata(
            integrity_before=integrity_before,
            integrity_after=check_official_integrity(),
            contract=contract,
            arrays=arrays,
            scaler=scaler,
            policy=policy,
            shared_parameter_count=shared_parameter_count,
            city_specific_buffer_count=city_specific_buffer_count,
            actual_pretrain_epochs=actual_pretrain_epochs,
            actual_finetune_epochs=actual_finetune_epochs,
            pretrain_stop=pretrain_stop,
            finetune_stop=finetune_stop,
        )
        metadata["canonical_protocol"] = "canonical_mainmodel"
        metadata["canonical_protocol_file_hashes"] = validate_protocol_hash()
        (self.run_dir / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.log("[Test] aligned_summary.csv written")
        logger.log("[Done] AirFormer-Adapted run completed")
        return self.run_dir

    def _write_history(self, history):
        keys = sorted({key for row in history for key in row})
        with (self.run_dir / "train_history.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader()
            writer.writerows(history)

    def _metadata(self, integrity_before, integrity_after, contract, arrays, scaler, policy, shared_parameter_count, city_specific_buffer_count, actual_pretrain_epochs, actual_finetune_epochs, pretrain_stop, finetune_stop):
        sample_meta = json.loads((arrays[self.args.target_city]["artifact_dir"] / "preprocessing_metadata.json").read_text(encoding="utf-8"))
        is_smoke = any(int(value) > 0 for value in (self.args.max_epochs_override, self.args.pretrain_max_batches, self.args.finetune_max_batches, self.args.val_max_batches, self.args.test_max_batches))
        return {
            "model": "airformer",
            "display_name": self.display_name,
            "status": self.status,
            "experiment_mode": self.args.experiment_mode,
            "adaptation_level": "paper_partition_and_available_weather_input",
            "exact_official_preprocessing": False,
            "official_model_class": "src.models.airformer.AirFormer",
            "official_source_file": contract["official_model_entry"],
            "official_source_modified": integrity_before["modified"] or integrity_after["modified"],
            "normalization": "canonical_mainmodel_source_global",
            "scaler_fit_scope": "canonical_mainmodel_source_train_only",
            "imputation_scope": "canonical_mainmodel_source_train_only",
            "imputation_method": "canonical_mainmodel_source_global_feature_mean",
            "original_missing_mask_preserved": True,
            "filled_values_used_as_targets": False,
            "split_window_policy": "history_and_future_fully_inside_split",
            "allow_history_cross_split": self.args.allow_history_cross_split,
            "hourly_continuity_required": True,
            "timestamp_semantics": self.args.timestamp_semantics,
            "timezone_conversion_applied": sample_meta["cache_key"].get("timezone_conversion_applied", False),
            "city_timezones": {"北京": "Asia/Shanghai", "宜宾": "Asia/Shanghai", "武汉": "Asia/Shanghai", "伦敦": "Europe/London"},
            "prediction_loss_scale": "inverse_transformed_real_pollutant_scale",
            "validation_selection_metric": "inverse_transformed_prediction_mae",
            "reconstruction_loss_scale": "source_global_normalized_scale",
            "kl_loss_scale": "latent_distribution",
            "partition_source": "paper_reimplementation",
            "partition_algorithm": "centered_8_sector_dartboard",
            "dartboard": self.args.dartboard,
            "distance_formula": "haversine",
            "direction_sector_offset_degrees": 22.5,
            "weather_category_mode": sample_meta["weather_category_mode"],
            "weather_information_available": sample_meta["weather_information_available"],
            "raw_official_input_dim": 17,
            "model_start_conv_input_dim": 28,
            "official_reconstructed_pollutant_count": 6,
            "adapted_reconstructed_pollutant_count": 4,
            "source_cities": self._cities(),
            "target_city": self.args.target_city,
            "source_global_scaler": scaler.state_dict(),
            "lag": self.args.lag,
            "pre_len": self.args.pre_len,
            "seed": self.args.seed,
            "requested_pretrain_epochs": self.args.pretrain_epochs,
            "actual_pretrain_epochs": actual_pretrain_epochs,
            "best_pretrain_epoch": pretrain_stop.best_epoch,
            "best_source_val_mae": pretrain_stop.best,
            "pretrain_early_stopped": pretrain_stop.stopped,
            "requested_finetune_epochs": self.args.finetune_epochs,
            "actual_finetune_epochs": actual_finetune_epochs,
            "best_finetune_epoch": finetune_stop.best_epoch,
            "best_target_val_mae": finetune_stop.best,
            "finetune_early_stopped": finetune_stop.stopped,
            "early_stop_patience": self.args.early_stop_patience,
            "early_stop_min_delta": self.args.early_stop_min_delta,
            "cache_validated": True,
            "cache_configuration_hash": sample_meta["artifact_hashes"]["assignment"],
            "shared_parameter_count": shared_parameter_count,
            "city_specific_parameter_count": 0,
            "city_specific_buffer_count": city_specific_buffer_count,
            "training_loss_protocol": "official_formula_real_scale_prediction_adapted_4_pollutant_reconstruction",
            "optimizer": "Adam",
            "scheduler": "MultiStepLR",
            "gradient_clip": 5.0,
            "future_covariates_used": False,
            "eval_mc_samples": self.args.eval_mc_samples,
            "is_smoke_run": is_smoke,
        }
