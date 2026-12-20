# EITPose
This is a research repository for [EITPose: Wearable and Practical Electrical Impedance Tomography for Continuous Hand Pose Estimation]() (CHI 2024). It contains the following:

![](https://github.com/SPICExLAB/EITPose/blob/main/media/media1.gif?raw=true)
![](https://github.com/SPICExLAB/EITPose/blob/main/media/media2.gif?raw=true)

- Datasets for the 3 evaluations described in the paper: 
    - EIT/hand pose within sessions, across sessions, across users
    - EIT/hand pose within sessions across a long period of time
    - EIT/hand gesture within sessions and across users
- Data Visualizer for the provided datasets
- Evaluation experiments:
    - MPJPE Within Session
    - MPJPE Cross Session
    - MPJPE Cross User
    - MPJPE Longitudinal
    - Gesture Classification Within Session
    - Gesture Classification Cross User

## File Structure
```
EITPose
|- src
    |- analysis
        |- evaluation
            |- etr/          - ExtraTrees regression (original and standardized)
            |- ridge/        - Ridge regression
            |- svr/          - Support vector regression
            |- mlp/          - Single-frame MLP
            |- mlp_temporal/ - MLP with 10-frame windows
            |- cnn1d/        - Temporal 1D-CNN with 10-frame windows
            |- etc/          - ExtraTrees gesture classification
            |- experiment.py
            |- experiments_runner.py
            |- experiment_results: folder containing output of experiments
        |- models - models used during evaluation
        |- preprocessing - helper files
    |- data
        |- processed_gesture_data: dataset with matched EIT data and labeled gestures
        |- processed_longitudinal_data: dataset with matched EIT data and hand poses during the longitudinal study
        |- processed_pose_data: dataset with matched EIT data and hand poses during cross session and cross user study
    |- data_visualizer
        |- DataComparator.py: GUI application to visualize various datasets
```

## Demos

### Data Visualizer
Change Directories to the correct folder:
```bash
cd ./EITPose/src/data_visualizer
```
Run the Visualizer:
```bash
python DataComparator.py
```
Select "Load File" and choose the desired data file to visualize (see "Available Datasets" below).\
Hit the "Play" button or move the slider timeline to examine the data changing over time.

### Evaluation
Change Directories to the evaluation folder:
```bash
cd ./EITPose/src/analysis/evaluation
```
Run one of the evaluations. For example to evaluate the Mean Per Joint Positional Error (MPJPE) within session:
```bash
python etr/experiment_mpjpe_within_session.py
```
Other within-session runs (choose one):
```bash
python ridge/experiment_mpjpe_within_session_ridge.py
python svr/experiment_mpjpe_within_session_svr.py
python mlp/experiment_mpjpe_within_session_mlp.py
python mlp_temporal/experiment_mpjpe_within_session_mlp_temporal.py
```
Replace `within_session` with `cross_session` or `cross_user` for the other protocols.

Outputs will be saved to EITPose/src/analysis/evaluation/experiment_results/


### ML・1D-CNN共通環境（WSL 2・CUDA）

全モデルでリポジトリ直下の `.venv` を共用する。WSLでは依存関係を `requirements-experiment.in` からインストールする。
既に `.venv` がある場合は作成をスキップする。この環境で学習中の場合は、終了してから依存関係を更新する。
[PyTorch公式のインストール手順](https://pytorch.org/get-started/locally/) で、ドライバーに対応するCUDA版を確認する。

```bash
nvidia-smi
test -d .venv || uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install --torch-backend=auto -r requirements-experiment.in
uv pip check
python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python src/analysis/evaluation/cnn1d/experiment_mpjpe_within_session_cnn1d.py
```

他の評価ではファイル名の `within_session` を `cross_session` または `cross_user` に変更する。
時系列MLPと同じく記録ごとに先頭を補完し、10フレーム×48チャンネルを時間方向に畳み込む。
標準化後の座標でMSEを最小化し、逆変換後にMPJPE（mm）を計算する。
既定はCUDA、30エポック、バッチサイズ256。CUDAが使えない場合は停止する。
データ読み込み・前処理・評価はCPUを使う。上記のスレッド指定はCPUの数値計算ライブラリ向けで、プロセス全体の使用率を保証しない。

## 前処理の方針（手の姿勢推定・回帰）

今回のモデル比較では、全6条件でデータ品質の確認と移動平均の除去（Rolling Demean）を共通に行う。ETRは論文の設定を維持し、他のモデルには下表のとおり標準化を適用する方針。

| 処理 | ETR | Ridge | SVR | MLP | 時系列MLP | 1D-CNN |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| 欠損値・外れ値の確認 | ○ | ○ | ○ | ○ | ○ | ○ |
| Rolling Demean | ○ | ○ | ○ | ○ | ○ | ○ |
| 入力の標準化（StandardScaler） | × | ○ | ○ | ○ | ○ | ○ |
| 出力の標準化（StandardScaler） | × | × | ○ | ○ | ○ | ○ |

### 処理の順序

1. **データ品質を確認する。**  `eit_data` の `check_quality` を `True` にすると、移動平均除去前に記録ごとにNaN・無限大・外れ値候補の件数をログに出す。各チャンネルの有限値から四分位範囲（IQR）を求め、`Q1 − 1.5 × IQR` 未満または `Q3 + 1.5 × IQR` 超の値を外れ値候補とする。外れ値は自動削除せず、手の動きによる変化か計測異常かを確認してから扱いを決める。
2. **記録ごとに移動平均を引く。** EIT信号の48チャンネルそれぞれで、現在までの直近40秒相当の平均を引き、緩やかな信号のずれを抑える。記録の冒頭では、その時点までのサンプルだけを使う。[既存の前処理](src/analysis/preprocessing/data_loader.py) と記録別の窓幅を流用する。
3. **データを分割してから標準化する。** 各分割の学習データだけで入力用・出力用の平均と標準偏差を求める。検証・テストデータには同じ値を使う。入力の `x_scale` と出力の `y_scale` には、それぞれ `False`（無効）、`'minmax'`（MinMaxScaler）、`'standard'`（StandardScaler）のいずれかを指定する。`True` は指定できない。
4. **モデルに合わせて入力を整形し、学習・評価する。** 出力を標準化した場合は、予測値と正解値を元の座標スケールに戻してからMPJPE（mm）を計算する。

ローパスフィルタ（LPF）、一階差分、主成分分析（PCA）は今回の比較では保留とする。

## Available Datasets
- EITPose/src/data/processed_pose_data: EIT/hand pose within sessions, across sessions, across users
- EITPose/src/data/processed_longitudinal_data: EIT/hand pose within sessions across a long period of time
- EITPose/src/data/processed_gesture_data: EIT/hand gesture within sessions and across users

### Models
No models have been uploaded because they are quite large for certain experiment configurations. However, the given experiments can produce the models by setting the "save_model" parameter to True and running the experiment.

## System Requirements
This was written in python3 (3.8.16) using sci-kit learning as the main ML libraries. This was developed in a Windows environment, but should run in Mac and Linux too. The environment.yml file here can be used to initialize a conda environment:
```bash
conda env create -f environment.yml
```
\
If you are not using Anaconda, you can also use pip to install the required python libraries:
```bash
pip install -r requirements.txt
```

## Reference

Alexander Kyu, Hongyu Mao, Junyi Zhu, Mayank Goel, and Karan Ahuja. 2024. EITPose: Wearable and Practical Electrical Impedance Tomography for Continuous Hand Pose Estimation. In Proceedings of the CHI Conference on Human Factors in Computing Systems (CHI '24). Association for Computing Machinery, New York, NY, USA, Article 402, 1–10. 

[Read or Download the paper here.](https://doi.org/10.1145/3613904.3642663)


BibTex Reference:
```
@inproceedings{10.1145/3613904.3642663,
author = {Kyu, Alexander and Mao, Hongyu and Zhu, Junyi and Goel, Mayank and Ahuja, Karan},
title = {EITPose: Wearable and Practical Electrical Impedance Tomography for Continuous Hand Pose Estimation},
year = {2024},
isbn = {9798400703300},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
url = {https://doi.org/10.1145/3613904.3642663},
doi = {10.1145/3613904.3642663},
abstract = {Real-time hand pose estimation has a wide range of applications spanning gaming, robotics, and human-computer interaction. In this paper, we introduce EITPose, a wrist-worn, continuous 3D hand pose estimation approach that uses eight electrodes positioned around the forearm to model its interior impedance distribution during pose articulation. Unlike wrist-worn systems relying on cameras, EITPose has a slim profile (12 mm thick sensing strap) and is power-efficient (consuming only 0.3 W of power), making it an excellent candidate for integration into consumer electronic devices. In a user study involving 22 participants, EITPose achieves with a within-session mean per joint positional error of 11.06 mm. Its camera-free design prioritizes user privacy, yet it maintains cross-session and cross-user accuracy levels comparable to camera-based wrist-worn systems, thus making EITPose a promising technology for practical hand pose estimation.},
booktitle = {Proceedings of the CHI Conference on Human Factors in Computing Systems},
articleno = {402},
numpages = {10},
keywords = {Electrical Impedance Tomography, Extended Reality, Hand Gesture, Hand Pose, Input, Interaction Technique, Natural User Interfaces},
location = {<conf-loc>, <city>Honolulu</city>, <state>HI</state>, <country>USA</country>, </conf-loc>},
series = {CHI '24}
}
```

## Disclaimer

```
THE PROGRAM IS DISTRIBUTED IN THE HOPE THAT IT WILL BE USEFUL, BUT WITHOUT ANY WARRANTY. IT IS PROVIDED "AS IS" WITHOUT WARRANTY OF ANY KIND, EITHER EXPRESSED OR IMPLIED, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE. THE ENTIRE RISK AS TO THE QUALITY AND PERFORMANCE OF THE PROGRAM IS WITH YOU. SHOULD THE PROGRAM PROVE DEFECTIVE, YOU ASSUME THE COST OF ALL NECESSARY SERVICING, REPAIR OR CORRECTION.

IN NO EVENT UNLESS REQUIRED BY APPLICABLE LAW THE AUTHOR WILL BE LIABLE TO YOU FOR DAMAGES, INCLUDING ANY GENERAL, SPECIAL, INCIDENTAL OR CONSEQUENTIAL DAMAGES ARISING OUT OF THE USE OR INABILITY TO USE THE PROGRAM (INCLUDING BUT NOT LIMITED TO LOSS OF DATA OR DATA BEING RENDERED INACCURATE OR LOSSES SUSTAINED BY YOU OR THIRD PARTIES OR A FAILURE OF THE PROGRAM TO OPERATE WITH ANY OTHER PROGRAMS), EVEN IF THE AUTHOR HAS BEEN ADVISED OF THE POSSIBILITY OF SUCH DAMAGES.
```
