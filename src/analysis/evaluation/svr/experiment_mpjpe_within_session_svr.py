from copy import deepcopy
from pathlib import Path
import sys

path_to_root = Path(__file__).resolve().parents[4]
sys.path.append(str(path_to_root))

from src.analysis.evaluation.etr.experiment_mpjpe_within_session_standard import (
    experiment_params_list as base_experiments,
)
from src.analysis.evaluation.experiments_runner import ETRExperimentRunner
from src.analysis.models.SVR import SVR


# Keep the same recordings, split protocol and signal preprocessing as ETR.
experiment_params_list = deepcopy(base_experiments)
params = experiment_params_list[0]['experiment_params']
params.update({
    'model': SVR,
    'modelname': SVR.MODELNAME,
    'model_params': {'kernel': 'rbf', 'C': 1.0, 'epsilon': 0.1},
    'x_scale': 'standard',
    'y_scale': 'standard',
    'window': 1,
    'window_stride': 1,
    'data_shape': '1d',
})

if __name__ == '__main__':
    testrunner = ETRExperimentRunner(
        experiment_params_list,
        Path(__file__).stem,
        path_to_data=path_to_root / 'src' / 'data' / 'processed_pose_data',
    )
    testrunner.run()
