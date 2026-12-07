"""Computes the signal-denoising lookup table: the mean reconstruction error over 64 fixed samples at all
400 grid points, solved at accuracy 1e-15, used as ground truth in the figures. Writes
configs/data/signal_denoising/2-parameter-nu=-2.5.json."""
import numpy as np
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from src.BO.surrogate import GPSurrogateModel
from src.BO.acquisition import GP_UCB_AcquisitionFunction
from src.BO.accuracy_schedule import FixedAccuracySchedule
from src.BOVIP import BOVIP_Runner
from src.problems import signal_denoising_problem, DENOISING_GRID
import pandas as pd
import os
from tqdm import tqdm


kernel = C(1000.0) * RBF(length_scale=1.0)
param_space = DENOISING_GRID
param_space_log10 = np.log10(param_space)

bip, vip = signal_denoising_problem(seed=1234567, grid=param_space)
surrogate_model = GPSurrogateModel(
    grid=param_space_log10, kernel=kernel, seed=1234567)
acquisition_function = GP_UCB_AcquisitionFunction(
    model=surrogate_model, delta=0.95)
accuracy_schedule = FixedAccuracySchedule(tol=1e-15)
# f"{args.output_dir}/{args.acq}_{args.schedule}_seed{args.seed:03d}.json"
log_path = "None"
bovip = BOVIP_Runner(vip=vip, surrogate_model=surrogate_model, acquisition_function=acquisition_function,
                     accuracy_schedule=accuracy_schedule, log_path=log_path, N_samples=64, n_jobs=64, seed=1234567)
indices = np.arange(400)
xs, ys = bip.sample_data(64)
losses = []
for idx in tqdm(indices):
    loss, _, _, _, _ = bovip.evaluate_upper_level(idx, 1e-15, data=(xs, ys))
    losses.append((idx, -loss))
rows = [(idx, loss, param_space[idx, 0], param_space[idx, 1], param_space[idx, 2])
        for idx, loss in losses]
os.makedirs("configs/data/signal_denoising", exist_ok=True)
pd.DataFrame(rows, columns=["idx", "loss", "lambda", "tau", "nu"]).to_json(
    "configs/data/signal_denoising/2-parameter-nu=-2.5.json")
