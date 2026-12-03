from spatiotemporal_baselines.trainers.airformer_trainer import AirFormerTrainer
from spatiotemporal_baselines.trainers.staeformer_trainer import STAEformerTrainer
from spatiotemporal_baselines.trainers.testam_trainer import TESTAMTrainer
from spatiotemporal_baselines.trainers.stone_trainer import STONETrainer

MODEL_REGISTRY = {
    'airformer': {
        'trainer': AirFormerTrainer,
        'status': 'unsupported_missing_official_inputs',
        'display_name': 'AirFormer-Transfer',
        'reason': AirFormerTrainer.reason,
        'future_covariates_used': False,
    },
    'staeformer': {
        'trainer': STAEformerTrainer,
        'status': 'supported_multisource_pretrain_finetune',
        'display_name': 'STAEformer-Transfer',
        'reason': 'Official STAEformer structure is retained; city-specific node/adaptive embeddings are not transferred.',
        'future_covariates_used': False,
    },
    'testam': {
        'trainer': TESTAMTrainer,
        'status': 'supported_multisource_pretrain_finetune',
        'display_name': 'TESTAM-Transfer',
        'reason': 'Official TESTAM experts, MemoryGate, route outputs, and gate losses are retained.',
        'future_covariates_used': False,
    },
    'stone': {
        'trainer': STONETrainer,
        'status': 'unsupported_missing_official_inputs',
        'display_name': 'STONE-Transfer',
        'reason': STONETrainer.reason,
        'future_covariates_used': True,
    },
}


def runnable_models():
    return [k for k, v in MODEL_REGISTRY.items() if v['status'] in {'supported', 'supported_transfer_adaptation', 'supported_multisource_pretrain_finetune'}]
