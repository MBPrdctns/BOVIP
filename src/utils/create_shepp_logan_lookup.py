"""Computes the CT lookup table: the mean reconstruction error over 64 fixed samples at all 1600 grid
points, solved at accuracy 1e-8, used as ground truth in the figures. Writes
configs/data/shepp-logan/2-parameter-lookup-128x128-100angles-100rays.json."""
import os
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.BO.surrogate import GPSurrogateModel
from src.BO.acquisition import GP_UCB_AcquisitionFunction
from src.BO.accuracy_schedule import FixedAccuracySchedule
from src.BOVIP import BOVIP_Runner
from src.problems import ct_problem, CT_GRID

kernel = None
param_space = CT_GRID
param_space_log10 = np.log10(param_space)

LOOKUP_SEED = 999999
N_SAMPLES = 64
ACCURACY = 1e-8  

bip, vip = ct_problem(seed=LOOKUP_SEED, grid=param_space)
surrogate_model = GPSurrogateModel(
    grid=param_space_log10, kernel=kernel, seed=LOOKUP_SEED)
acquisition_function = GP_UCB_AcquisitionFunction(
    model=surrogate_model, delta=0.95)
accuracy_schedule = FixedAccuracySchedule(tol=ACCURACY)
bovip = BOVIP_Runner(
    vip=vip, surrogate_model=surrogate_model, acquisition_function=acquisition_function,
    accuracy_schedule=accuracy_schedule, log_path="None", N_samples=N_SAMPLES, n_jobs=64, seed=LOOKUP_SEED,
)

indices = np.arange(len(param_space))
xs, ys = bip.sample_data(N_SAMPLES)

rows = []
for idx in tqdm(indices):
    loss, variance_estimate, n_iters, measured_bias, _ = bovip.evaluate_upper_level(
        int(idx), ACCURACY, data=(xs, ys))
    rows.append((int(idx), -loss, variance_estimate,
                param_space[idx, 0], param_space[idx, 1], param_space[idx, 2]))

os.makedirs("configs/data/shepp-logan", exist_ok=True)
out_path = "configs/data/shepp-logan/2-parameter-lookup-128x128-100angles-100rays.json"
pd.DataFrame(rows, columns=["idx", "loss", "variance",
             "lambda", "tau", "nu"]).to_json(out_path)
print(f"saved {len(rows)} rows to {out_path}")
