from copy import deepcopy
from pathlib import Path
import sys

path_to_root = Path(__file__).resolve().parents[4]
sys.path.append(str(path_to_root))

from src.analysis.evaluation.etr.experiment_mpjpe_within_session_standard import (
    experiment_params_list as base_experiments,
)
from src.analysis.evaluation.experiments_runner import ETRExperimentRunner
from src.analysis.models.CNN1D import CNN1D


# Keep the same recordings, split protocol and signal preprocessing as ETR.
experiment_params_list = deepcopy(base_experiments)
params = experiment_params_list[0]['experiment_params']
params.pop('gpu', None)  # Device selection is handled by PyTorch.
params.update({
    'model': CNN1D,
    'modelname': CNN1D.MODELNAME,
    'model_params': {
        'device': 'cuda',
        'epochs': 30,
        'batch_size': 256,
        'lr': 0.001,
        'random_state': 42,
    },
    'x_scale': 'standard',
    'y_scale': 'standard',
    'window': 10,
    'window_stride': 1,
    'data_shape': '1d',
    'pad_recording_start': True,
})

if __name__ == '__main__':
    testrunner = ETRExperimentRunner(
        experiment_params_list,
        Path(__file__).stem,
        path_to_data=path_to_root / 'src' / 'data' / 'processed_pose_data',
    )
    testrunner.run()
