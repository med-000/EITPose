from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src.analysis.models.MLPTorch import MLPTorch
from src.analysis.preprocessing.scaling import inverse_prediction, make_scaler


class ScalingTest(unittest.TestCase):
    def test_clips(self):
        x = np.zeros((20, 1))
        x[0] = 10
        scaler = make_scaler('standard_clip', 'x_scale')
        self.assertEqual(scaler.fit_transform(x).max(), 3)
        self.assertEqual(scaler.transform([[-100]]).item(), -3)
        y = np.array([[0., 4.], [1., 4.], [2., 4.]])
        test = np.array([[-100., -2.], [100., 9.]])
        for mode in ('clip', 'standard_clip'):
            scaler = make_scaler(mode, 'y_scale')
            scaler.fit_transform(y)
            transformed = scaler.transform(test)
            np.testing.assert_allclose(inverse_prediction(scaler, transformed), y[[0, 2]])
            np.testing.assert_allclose(scaler.inverse_transform(transformed), test)

    def test_heads(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(20, 48))
        y = rng.normal(size=(20, 63))
        y[:, 0] = 7
        scaler = make_scaler('minmax_signed', 'y_scale')
        target = scaler.fit_transform(y)
        np.testing.assert_allclose(target[:, 0], 0)
        np.testing.assert_allclose(scaler.inverse_transform(scaler.transform(y + 2)), y + 2)
        for head in ('linear', 'tanh'):
            model = MLPTorch().set_params(dict(head=head, epochs=1)).train(x, target)
            raw = model.predict(x * 100)
            pred = inverse_prediction(scaler, raw)
            self.assertEqual(pred.shape, y.shape)
            np.testing.assert_allclose(pred[:, 0], 7)
            if head == 'tanh':
                np.testing.assert_allclose(pred, pred.clip(y.min(0), y.max(0)))
            else:
                self.assertGreater(abs(raw).max(), 1)
            with TemporaryDirectory() as folder:
                model.save_model(folder + '/test')
                restored = MLPTorch().load_model(folder + '/test.pkl')
                np.testing.assert_allclose(restored.predict(x * 100), raw)

    def test_evaluation_files(self):
        root = Path(__file__).resolve().parents[1] / 'src/analysis/evaluation'
        for split in ('within_session', 'cross_session', 'cross_user'):
            for model in ('mlp', 'ridge', 'mlp_torch'):
                heads = ('linear', 'tanh') if model == 'mlp_torch' else ('xclip', 'yclip', 'xclip_yclip')
                for suffix in heads:
                    path = root / model / f'experiment_mpjpe_{split}_{model}_{suffix}.py'
                    with self.subTest(path=path), patch(
                        'src.analysis.evaluation.experiments_runner.ETRExperimentRunner'
                    ) as runner:
                        runpy.run_path(str(path), run_name='__main__')
                        runner.return_value.run.assert_called_once()
                        configs, name = runner.call_args.args
                        self.assertEqual(name, path.stem)
                        params = configs[0]['experiment_params']
                        self.assertEqual(params['model'].MODELNAME, model)
                        params['model']().set_params(params['model_params'])
                        self.assertEqual(params['x_scale'], 'standard_clip' if 'xclip' in suffix else 'standard')
                        if model == 'mlp_torch':
                            self.assertEqual(params['model_params']['head'], suffix)
                            self.assertEqual(params['y_scale'], 'minmax_signed')
                        else:
                            expected = 'standard' if model == 'mlp' else False
                            if 'yclip' in suffix:
                                expected = 'standard_clip' if model == 'mlp' else 'clip'
                            self.assertEqual(params['y_scale'], expected)
