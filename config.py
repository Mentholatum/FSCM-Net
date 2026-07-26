"""
Experiment configuration file
Extended from config file from original PANet Repository
"""
import sys

sys.path.append('..')

import glob
import itertools
import os
import sacred
from sacred import Experiment
from sacred.observers import FileStorageObserver
from sacred.utils import apply_backspaces_and_linefeeds
from utils import *
from yacs.config import CfgNode as CN

sacred.SETTINGS['CONFIG']['READ_ONLY_CONFIG'] = False
sacred.SETTINGS.CAPTURE_MODE = 'no'

ex = Experiment("CDFS")
ex.captured_out_filter = apply_backspaces_and_linefeeds

###### Set up source folder ######
source_folders = ['.', './dataloaders', './models', './utils']
sources_to_save = list(itertools.chain.from_iterable(
    [glob.glob(f'{folder}/*.py') for folder in source_folders]))
for source_file in sources_to_save:
    ex.add_source_file(source_file)


@ex.config
def cfg():
    """Default configurations"""
    seed = 2025
    gpu_id = 0
    num_workers = 4  # 0 for debugging.
    mode = 'train'
    read = True

    ## dataset
    # dataset = 'ABDOMEN_CT'
    # dataset = 'ABDOMEN_MR'
    # dataset = 'CARE_bssFP'
    # dataset = 'CARE_LGE'
    # dataset = 'Prostate_UCLH'
    dataset = 'Prostate_NCI'
    exclude_label = None  # None, for not excluding test labels; Setting 1: None, Setting 2: True
    # 1 for Liver, 2 for RK, 3 for LK, 4 for Spleen in 'CHAOST2'
    if dataset == 'CARE_LGE' or dataset == 'CARE_bssFP':
        n_sv = 1000
    else:
        n_sv = 5000
    min_size = 200
    max_slices = 3
    use_gt = False  # True - use ground truth as training label, False - use supervoxel as training label
    eval_fold = 0  # (0-4) for 5-fold cross-validation
    # test_label = [1, 2, 3, 4]  # for ct2mr
    # test_label = [1, 2, 3, 6]  # for mr2ct
    # test_label = [1, 2, 3]  # for Cardiac
    test_label = [1, 5, 6]  # for Prostate
    supp_idx = 2  # choose which case as the support set for evaluation, (0-4) for 'CHAOST2', (0-7) for 'CMR'
    n_part = 3  # for evaluation, i.e. 3 chunks

    ## training
    n_steps = 1000
    batch_size = 1
    n_shot = 1
    n_way = 1
    n_query = 1
    lr_step_gamma = 0.95
    bg_wt = 0.1
    t_loss_scaler = 0.0
    ignore_label = 255
    print_interval = 50
    save_snapshot_every = 1000
    max_iters_per_load = 1000  # epoch size, interval for reloading the dataset
    lambda_scl = 0.2
    temperature = 0.3

    # Network
    reload_model_path = ''

    optim_type = 'sgd'
    optim = {
        'lr': 1e-3,
        'momentum': 0.9,
        'weight_decay': 0.0005,
    }

    exp_str = '_'.join(
        [mode]
        + [dataset, ]
        + [f'cv{eval_fold}'])

    path = {
        'log_dir': './runs',
        'ABDOMEN_MR': {'data_dir': './data/ABD/ABDOMEN_MR'},
        'ABDOMEN_CT': {'data_dir': './data/ABD/ABDOMEN_CT'},
        'CARE_bssFP': {'data_dir': './data/CARE/bSSFP'},
        'CARE_LGE': {'data_dir': './data/CARE/LGE'},
        'Prostate_UCLH': {'data_dir': './data/Prostate/UCLH'},
        'Prostate_NCI': {'data_dir': './data/Prostate/NCI'},
    }



@ex.config_hook
def add_observer(config, command_name, logger):
    """A hook fucntion to add observer"""
    exp_name = f'{ex.path}_{config["exp_str"]}'
    observer = FileStorageObserver.create(os.path.join(config['path']['log_dir'], exp_name))
    ex.observers.append(observer)
    return config
