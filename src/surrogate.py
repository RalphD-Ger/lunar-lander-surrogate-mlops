import copy
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from skorch import NeuralNetRegressor
from skorch.callbacks import EarlyStopping
from torch.utils.data import DataLoader, TensorDataset

from src.env_utils import reset_env


class SurrogateNet(nn.Module):
    """
    Feedforward MLP approximating the LunarLander-v3 transition dynamics.
    """

    def __init__(
        self,
        in_dim: int = 12,
        out_dim: int = 8,
        h1: int = 128,
        h2: int = 128,
        act_cls=nn.ReLU,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, h1),
            act_cls(),
            nn.Linear(h1, h2),
            act_cls(),
            nn.Linear(h2, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def prepare_surrogate_data(
    X: np.ndarray,
    Y: np.ndarray,
    test_size: float = 0.2,
    batch_size: int = 256,
    seed: int = 42,
):
    """
    Split, standardize, and wrap transition arrays into PyTorch DataLoaders.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    X_train, X_val, y_train, y_val = train_test_split(
        X, Y, test_size=test_size, random_state=seed
    )

    scaler_X = StandardScaler().fit(X_train)
    scaler_y = StandardScaler().fit(y_train)

    X_train_s = scaler_X.transform(X_train)
    X_val_s = scaler_X.transform(X_val)
    y_train_s = scaler_y.transform(y_train)
    y_val_s = scaler_y.transform(y_val)

    train_ds = TensorDataset(torch.from_numpy(X_train_s), torch.from_numpy(y_train_s))
    val_ds = TensorDataset(torch.from_numpy(X_val_s), torch.from_numpy(y_val_s))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "X_train": X_train_s,
        "y_train": y_train_s,
        "scaler_X": scaler_X,
        "scaler_y": scaler_y,
    }


def train_surrogate(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    lr: float = 3e-4,
    n_epochs: int = 50,
    patience: int = 5,
    delta: float = 0.001,
) -> Dict[str, list]:
    """
    Train SurrogateNet with MSE loss and validation-based early stopping.
    """
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    counter = 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, n_epochs + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                val_loss += criterion(model(xb), yb).item() * xb.size(0)

        train_loss /= len(train_loader.dataset)
        val_loss /= len(val_loader.dataset)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val - delta:
            best_val = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print(f"Early stop at epoch {epoch:02d} (val MSE: {val_loss:.4f})")
                break

    model.load_state_dict(best_weights)
    return history


def save_surrogate(model: nn.Module, scaler_X, scaler_y, path: str = "models/surrogate_lander.pt"):
    """
    Save model weights together with input/output scalers.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state": model.state_dict(), "scaler_X": scaler_X, "scaler_y": scaler_y},
        out_path,
    )


def evaluate_one_step_error(
    model: nn.Module,
    scaler_X,
    scaler_y,
    env,
    agent,
    device: torch.device,
    n_steps: int = 20_000,
) -> Tuple[float, float]:
    """
    Compare one-step surrogate predictions against true LunarLander transitions.
    """
    model.eval()
    mse_list, mae_list = [], []
    obs = reset_env(env)

    for _ in range(n_steps):
        action, _ = agent.predict(obs, deterministic=True)
        next_obs, _, term, trunc, _ = env.step(action)

        feat = np.concatenate([obs, np.eye(4)[int(action)]]).astype(np.float32)
        feat_t = torch.from_numpy(scaler_X.transform(feat[None])).to(device)
        with torch.no_grad():
            pred_scaled = model(feat_t).cpu().numpy()
        pred = scaler_y.inverse_transform(pred_scaled)[0]

        mse_list.append(mean_squared_error(next_obs, pred))
        mae_list.append(mean_absolute_error(next_obs, pred))

        obs = reset_env(env) if (term or trunc) else next_obs

    return float(np.mean(mse_list)), float(np.mean(mae_list))


def run_hyperparameter_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    device: torch.device,
    n_iter: int = 20,
    cv: int = 3,
    random_state: int = 42,
) -> RandomizedSearchCV:
    """
    Wrap SurrogateNet via skorch and tune hyperparameters with RandomizedSearchCV.
    """
    early = EarlyStopping(
        monitor="valid_loss",
        patience=5,
        threshold=0.001,
        threshold_mode="abs",
        lower_is_better=True,
    )

    net = NeuralNetRegressor(
        SurrogateNet,
        max_epochs=50,
        batch_size=256,
        optimizer=torch.optim.Adam,
        criterion=nn.MSELoss,
        device=device,
        callbacks=[early],
        verbose=0,
    )

    param_dist = {
        "lr": [0.0001, 0.001, 0.002, 0.005, 0.01],
        "module__h1": [32, 64, 128, 256],
        "module__h2": [32, 64, 128, 256],
        "batch_size": [128, 256, 512],
    }

    search = RandomizedSearchCV(
        estimator=net,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring="neg_mean_squared_error",
        cv=cv,
        random_state=random_state,
    )
    search.fit(X_train, y_train)
    return search