import gc
import os
import sys
from collections import defaultdict
from copy import deepcopy
from typing import Any, Optional, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

#from comet_ml import Experiment

from typing import Any

from scipy.signal import savgol_filter
import torch.optim as optim
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

from galaxy.config import settings






#добавленная часть

import torch
import torch.nn.functional as F

def _sz_fshape(freqs_hz):
    """Возвращает нормированную форму tSZ f(x) для заданных частот (список Hz)."""
    h = 6.62607015e-34  # Дж·с
    kB = 1.380649e-23   # Дж/К
    Tcmb = 2.726        # K
    xs = torch.tensor([h*nu/(kB*Tcmb) for nu in freqs_hz], dtype=torch.float32)  # [C]
    ex = torch.exp(xs)
    f = xs * (ex + 1.0) / (ex - 1.0 + 1e-12) - 4.0  # f(x)=x*(e^x+1)/(e^x-1)-4
    f = f / (f.norm() + 1e-12)  # нормируем: сравниваем форму, не амплитуду
    return f  # [C]

def tsz_prior_loss(inputs, targets, fshape, alpha_pos=1.0, alpha_neg=0.5, eps=1e-8):
    """
    inputs: [B,C,H,W] — исходные канальные карты (например, ACT 98/150/220 ГГц)
    targets: [B] или [B,1] — 1: есть кластер (ожидаем tSZ), 0: нет
    fshape: [C] — нормированная эталонная форма tSZ
    Возвращает скалярный штраф.
    """
    if fshape is None:
        return inputs.new_tensor(0.0)
    if inputs.dim() < 4:
        return inputs.new_tensor(0.0)

    B, C = inputs.shape[:2]
    C_t = fshape.numel()
    if C < C_t:
        return inputs.new_tensor(0.0)

    s = inputs.mean(dim=(2, 3))  # [B,C]
    if C != C_t:
        s = s[:, :C_t]

    s = s / (s.norm(dim=1, keepdim=True) + eps)


    # косинусное сходство с шаблоном tSZ
    cos_sim = (s * fshape.unsqueeze(0)).sum(dim=1)  # [B], ~[-1..1]

    # приведём targets к [B] float
    if targets.dim() > 1:
        t = targets.float().view(B, -1).mean(dim=1)
    else:
        t = targets.float()

    # положительные: хотим cos_sim → 1 (штрафуем 1-cos)
    L_pos = (1.0 - cos_sim).clamp_min(0.0)
    # отрицательные: не хотим «похоже» (штрафуем положит. cos)
    L_neg = F.relu(cos_sim)

    L = alpha_pos * (t * L_pos) + alpha_neg * ((1.0 - t) * L_neg)
    return L.mean()

# def tsz_prior_aux_bce(logits, inputs, targets, fshape, eps=1e-8):
#     """
#     Делает из косинусного сходства со спектром tSZ вспомогательную цель
#     и оптимизирует её через BCE с логитами модели.
#     Это даёт градиент по весам модели.
#     """
#     if fshape is None or inputs.dim() < 4:
#         return logits.new_tensor(0.0)

# B, C = inputs.shape[:2]
# C_t = fshape.numel()
# if C < C_t:
#     # во входе меньше каналов, чем нужно для приора — выключаем приор
#     return logits.new_tensor(0.0)

# # средний по H,W спектр
# s = inputs.mean(dim=(2, 3))                      # [B,C]

# # если входа больше (например, C=3, а fshape на 2 частоты) — берём первые 2
# # предполагается порядок каналов ACT: [98, 150, 220]
# if C != C_t:
#     s = s[:, :C_t]                               # [B,C_t]

# # нормируем ПОСЛЕ среза
# s = s / (s.norm(dim=1, keepdim=True) + eps)

#     cos_sim = (s * fshape.unsqueeze(0)).sum(dim=1)   # [B], ~[-1..1]

#     # переводим cos_sim в "вероятностную" цель
#     p_sz = ((cos_sim + 1.0) / 2.0).clamp(0.0, 1.0)   # [B]

#     if targets.dim() > 1:
#         t = targets.float().view(B, -1).mean(dim=1)
#     else:
#         t = targets.float()

#     aux_target = t * p_sz + (1.0 - t) * (1.0 - p_sz)   # [B]

#     return F.binary_cross_entropy_with_logits(
#         logits.view(B), aux_target
#     )

# #добавленная часть




def tsz_prior_aux_bce(logits, inputs, targets, fshape, sz_channel_idx=None, eps=1e-8):
    """
    Делает из косинусного сходства со спектром tSZ вспомогательную цель
    и оптимизирует её через BCE с логитами модели.
    Cрезаем лишние каналы справа, если их больше, чем в fshape.
    """
    if fshape is None or inputs.dim() < 4:
        return logits.new_tensor(0.0)

    B, C = inputs.shape[:2]
    C_t = fshape.numel()
    if C < C_t:
        # во входе меньше каналов, чем нужно для приора — выключаем приор
        return logits.new_tensor(0.0)

    # средний по H,W спектр
    s = inputs.mean(dim=(2, 3))                      # [B,C]

    # если входа больше (например, C=3, а fshape на 2 частоты) — берём первые 2
    # предполагается порядок каналов ACT: [98, 150, 220]
    #if C != C_t:
        #s = s[:, :C_t]                               # [B,C_t]


    if sz_channel_idx is not None:
        s = s[:, sz_channel_idx]
    elif C != C_t:
        s = s[:, :C_t]

    # нормируем ПОСЛЕ среза
    s = s / (s.norm(dim=1, keepdim=True) + eps)

    f = fshape.to(s.dtype)
    cos_sim = (s * f.unsqueeze(0)).sum(dim=1)          # [-1, 1]
    p_sz = ((cos_sim + 1.0) / 2.0).clamp(0.0, 1.0)     # [0, 1]

    # косинусное сходство
    #cos_sim = (s * fshape.unsqueeze(0)).sum(dim=1)   # [B], ~[-1..1]

    # мягкая "вероятность" SZ
    #p_sz = ((cos_sim + 1.0) / 2.0).clamp(0.0, 1.0)   # [B]

    # формируем таргет и считаем BCE с логитами модели
    if targets.dim() > 1:
        t = targets.float().view(B, -1).mean(dim=1)
    else:
        t = targets.float().view(B)

    aux_target = t * p_sz + (1.0 - t) * (1.0 - p_sz)  # [B]

    return F.binary_cross_entropy_with_logits(logits.view(B), aux_target)
# ------------------ <- вот тут функция заканчивается

#тоже добавил

# === helpers for adaptive SZ prior ===
def _central_crop_mean(inputs, frac=0.5):
    """Среднее по центральному кропу (усиливаем локальный SZ-сигнал).
    inputs: [B,C,H,W], frac in (0,1].
    """
    B, C, H, W = inputs.shape
    h = int(H * frac); w = int(W * frac)
    y0 = (H - h) // 2; x0 = (W - w) // 2
    patch = inputs[:, :, y0:y0+h, x0:x0+w]
    return patch.mean(dim=(2, 3))  # [B,C]

def _tsz_aux_for_frac(logits, inputs, targets, fshape, frac, sz_channel_idx=None, eps=1e-8):
    """Aux-приор только для положительных, рассчитанный на данном масштабе локализации (frac)."""
    if fshape is None or inputs.dim() < 4:
        return logits.new_tensor(0.0)
    B, C = inputs.shape[:2]
    Ct = fshape.numel()
    if C < Ct:
        return logits.new_tensor(0.0)

    # 1) спектр с центрального кропа (аналог «другого Γ»)
    #s = _central_crop_mean(inputs, frac=frac)  # [B,C]

    # 2) подгон по числу каналов (если нужно)
    #if C != Ct:
        #s = s[:, :Ct]

    s = _central_crop_mean(inputs, frac=frac)  # [B,C]

    if sz_channel_idx is not None:
        s = s[:, sz_channel_idx]
    elif C != Ct:
        s = s[:, :Ct]

    # 3) центрируем и нормируем по каналам — устойчивее к фону CMB
    s = s - s.mean(dim=1, keepdim=True)
    s = s / (s.norm(dim=1, keepdim=True) + eps)

    f = fshape.to(s.dtype)
    cos_sim = (s * f.unsqueeze(0)).sum(dim=1)              # [-1, 1]
    p_sz = ((cos_sim + 1.0) / 2.0).clamp(0.0, 1.0)         # [0, 1]

    # только положительные примеры
    if targets.dim() > 1:
        t = targets.float().view(B, -1).mean(dim=1)
    else:
        t = targets.float().view(B)
    mask_pos = (t > 0.5)
    if not mask_pos.any():
        return logits.new_tensor(0.0)

    return F.binary_cross_entropy_with_logits(
        logits.view(B)[mask_pos],
        p_sz.detach()[mask_pos]
    )
# === end helpers ===

#тоже добавил

#добавленная выше



torch.manual_seed(settings.SEED)


IS_CLUSTER_THRESHOLD = 0.5


class Trainer:
    """Trainer class for managing model training, validation, and testing."""

    
    def __init__(
    self,
    model_name: str,
    model: nn.Module,
    optimizer_name: str,
    optimizer: Optimizer,
    train_dataloader: DataLoader,
    val_dataloader: DataLoader,
    experiment: Any,  # <— т.к. в main.py может быть DummyExperiment
    criterion: Optional[nn.Module] = None,
    lr_scheduler: Optional[LRScheduler] = None,
    lr_scheduler_type: str = "per_epoch",
    batch_size: int = 128,
    fshape=None,
    lambda_sz: float = 0.0,
    sz_channel_idx: Optional[List[int]] = None,  # <— ДОБАВИТЬ
):
    
    
    
    
    
    
    #def __init__(
        #self,
        #model_name: str,
        #model: nn.Module,
        #optimizer_name: str,
        #optimizer: Optimizer,
        #train_dataloader: DataLoader,
        #val_dataloader: DataLoader,
        #experiment: Experiment,
        #criterion: Optional[nn.Module] = None,
        #lr_scheduler: Optional[LRScheduler] = None,
        #lr_scheduler_type: str = "per_epoch",
        #batch_size: int = 128,
        #fshape=None, #добавленный!!!
        #lambda_sz: float = 0.0, #добавленный!!!
    #):
        """
        Args:
            model_name (str): Name of the model.
            model (nn.Module): PyTorch model to train.
            optimizer_name (str): Name of the optimizer.
            optimizer (Optimizer): Optimizer instance.
            train_dataloader (DataLoader): DataLoader for training.
            val_dataloader (DataLoader): DataLoader for validation.
            experiment (Experiment): Comet.ml experiment for logging.
            criterion (Optional[nn.Module]): Loss function. Defaults to None.
            lr_scheduler (Optional[LRScheduler]): Learning rate scheduler. Defaults to None.
            lr_scheduler_type (str, optional): Scheduler type ('per_epoch' or 'per_batch'). Defaults to "per_epoch".
            batch_size (int, optional): Batch size. Defaults to 128.
        """

        self.model_name = model_name
        self.model = model
        self.optimizer_name = optimizer_name
        self.optimizer = optimizer
        self.criterion = criterion
        self.lr_scheduler = lr_scheduler
        self.lr_scheduler_type = lr_scheduler_type
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.experiment = experiment
        self.batch_size = batch_size

        self.train_table_data: list = []
        self.val_table_data: list = []
        self.history = defaultdict(list)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)
        self.global_step = 0
        self.cache = self.cache_states()

        self.fshape = fshape #добавленный!!!
        self.lambda_sz = lambda_sz #добавленный!!!

        self.sz_channel_idx = sz_channel_idx

        # --- adaptive SZ prior settings ---
        self.sz_fracs = [0.3, 0.5, 0.7]      # «масштабы» локализации (аналог разных Γ) #добавленный
        self.lambda_warmup_steps = 1000       # мягкое включение приора (~ одна эпоха, подбери) #добавленный


    def post_train_batch(self) -> None:
        """Post-processing after each training batch."""
        if self.lr_scheduler and self.lr_scheduler_type == "per_batch":
            self.lr_scheduler.step()

    def post_val_batch(self):
        pass

    def post_train_stage(self):
        pass

    def post_val_stage(self):
        # called after every end of val stage (equals to epoch end)
        if self.lr_scheduler is not None and self.lr_scheduler_type == "per_epoch":
            self.lr_scheduler.step()

    def save_checkpoint(self):

        filename = f"best_weights_{self.model.__class__.__name__}_{self.optimizer_name}_seed_{settings.SEED}.pth" #when changing naming, change the respective filename in segmentation.py too
        path = os.path.join(settings.BEST_MODELS_PATH, filename)

        torch.save(self.model.state_dict(), path)

    def log_metrics(
        self,
        loss: float,
        acc: float,
        mode: str,
        step: Optional[int] = None,
        epoch: Optional[int] = None,
    ) -> None:
        """Logs metrics to Comet.ml.

        Args:
            loss (float): Loss value.
            acc (float): Accuracy value.
            mode (str): Mode ('train' or 'val').
            step (Optional[int]): Step number. Defaults to None.
            epoch (Optional[int]): Epoch number. Defaults to None.
        """

        loss_name = f"{self.model_name}_{self.optimizer_name}_seed_{settings.SEED}_{mode}_loss"
        acc_name = f"{self.model_name}_{self.optimizer_name}_seed_{settings.SEED}_{mode}_acc"

        metrics = {
            loss_name: loss,
            acc_name: acc,
        }

        if epoch is not None:
            self.experiment.log_metrics(metrics, epoch=epoch)
        elif step is not None:
            self.experiment.log_metrics(metrics, step=step)

        else:
            raise ValueError("No step or epoch given")

    def train(self, num_epochs: int) -> Tuple[List[Tuple[int, float, float]], List[Tuple[int, float, float]]]:
        """Trains the model for a specified number of epochs.

        Args:
            num_epochs (int): Number of epochs to train.
        """
        model = self.model
        optimizer = self.optimizer

        best_loss = float("inf")  # +inf

        #  element 0 in tuple - # of the epoch, 1 - loss, 2 - accuracy
        train_data_list = []
        val_data_list = []

        for epoch in range(num_epochs):
            print(f"\nTraining: Epoch {epoch + 1}/{num_epochs}")

            torch.cuda.empty_cache()
            gc.collect()
            model.train()
            epoch_train_losses, epoch_train_accs = [], []

            for batch_idx, batch in enumerate(self.train_dataloader, start=1):
                *_, loss, acc = self.compute_all(batch)

                optimizer.zero_grad()
                loss.backward()
                if self.model.__class__.__name__ == "AlexNet" and isinstance(self.optimizer, (optim.SGD, optim.RAdam)):
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0) #to prevent gradient explosion
                optimizer.step()

                self.post_train_batch()

                self.log_metrics(
                    loss=loss.item(), acc=acc, mode="train", step=self.global_step
                )

                self.train_table_data.append([self.global_step, loss.item(), acc])

                epoch_train_losses.append(loss.item())
                epoch_train_accs.append(acc)

                self.global_step += 1

                sys.stdout.write(
                    f"\rBatch {batch_idx}/{len(self.train_dataloader)} | "
                    f"Loss: {np.mean(epoch_train_losses):.4f} | "
                    f"Accuracy: {np.mean(epoch_train_accs):.4f}"
                )
                sys.stdout.flush()

            print()

            train_loss = np.mean(epoch_train_losses)
            train_acc = np.mean(epoch_train_accs)

            self.log_metrics(
                loss=train_loss, acc=train_acc, mode="train", epoch=epoch + 1
            )

            train_data_list.append((epoch, train_loss, train_acc))

            print(f"Validation: Epoch {epoch + 1}/{num_epochs}")

            model.eval()
            val_losses, val_accs = [], []

            with torch.no_grad():
                for batch_idx, batch in enumerate(self.val_dataloader, start=1):
                    *_, loss, acc = self.compute_all(batch)
                    val_losses.append(loss.item())
                    val_accs.append(acc)

                    sys.stdout.write(
                        f"\rBatch {batch_idx}/{len(self.val_dataloader)} | "
                        f"Loss: {np.mean(val_losses):.4f} | "
                        f"Accuracy: {np.mean(val_accs):.4f}"
                    )
                    sys.stdout.flush()

            print()

            val_loss = np.mean(val_losses)
            val_acc = np.mean(val_accs)
            self.post_val_stage()

            self.log_metrics(loss=val_loss, acc=val_acc, mode="val", epoch=epoch)

            val_data_list.append((epoch, val_loss, val_acc))

            if val_loss < best_loss:
                self.save_checkpoint()
                best_loss = val_loss
                print(f"New best model saved with val_loss={val_loss:.4f}")

        return train_data_list, val_data_list

    def test(
        self, test_dataloader: DataLoader
    ) -> Tuple[pd.DataFrame, List[float], List[float]]:
        """Evaluates the model on a test dataset.

        Args:
            test_dataloader (DataLoader): DataLoader containing the test dataset.

        Returns:
            Tuple[pd.DataFrame, List[float], List[float]]:
                - Predictions DataFrame with columns for true labels, predicted labels, probabilities, and metadata.
                - List of loss values for each batch.
                - List of accuracy values for each batch.
        """
        torch.cuda.empty_cache()
        gc.collect()

        test_losses = []
        test_accs = []

        y_pred, y_probs, y_true, descriptions = (
            [],
            [],
            [],
            [],
        )  # y_true - the real class of object in the dataset

        print("\nTesting...")
        with torch.no_grad():
            for batch_idx, batch in enumerate(test_dataloader, start=1):
                logits, outputs, labels, loss, acc = self.compute_all(batch)

                test_losses.append(loss.item())
                test_accs.append(acc)

                y_probs.extend(torch.sigmoid(logits).data.cpu().numpy().ravel())
                y_pred.extend(outputs.data.cpu().numpy().ravel())
                y_true.extend(labels.data.cpu().numpy().ravel())

                descriptions.append(pd.DataFrame(batch["description"]))

                sys.stdout.write(
                    f"\rBatch {batch_idx}/{len(test_dataloader)} | "
                    f"Loss: {np.mean(test_losses):.4f} | "
                    f"Accuracy: {np.mean(test_accs):.4f}"
                )

                sys.stdout.flush()

        predictions = pd.concat(descriptions).reset_index(drop=True)
        predictions["y_pred"] = y_pred
        predictions["y_probs"] = y_probs
        predictions["y_true"] = y_true

        return (
            predictions,
            test_losses,
            test_accs,
        )

    def compute_all(self, batch: dict) -> tuple:
        """Computes logits, loss, and accuracy for a batch.

        Args:
            batch (dict): Input batch containing images and labels.

        Returns:
            tuple: Logits, outputs, labels, loss, and accuracy.
        """
        # удобно сделать функцию, в которой вычисляется лосс по пришедшему батчу
        x = batch["image"].to(self.device)
        y = batch["label"].float().to(self.device).view(-1, 1)
        logits = self.model(x)

        if logits.dim() > 2:
            logits = logits.view(-1, 1)
            
        assert self.criterion is not None

        #loss = self.criterion(logits, y)


        #if self.fshape is not None and self.lambda_sz > 0:
            #loss = loss + self.lambda_sz * tsz_prior_aux_bce(logits, x, y, self.fshape) #добавленный!!!, потом вернуть!!

        #loss = self.criterion(logits, y)

        #if self.fshape is not None and self.lambda_sz > 0:
            #aux = tsz_prior_aux_bce(logits, x, y, self.fshape)
            #loss = aux   # <-- чисто приор, без BCE
            #print(f"[DEBUG] step={self.global_step} aux={aux.item():.6f}")


       
       #добавил, но после статьи убрал (заменил)
       
        #loss = self.criterion(logits, y)

        #if self.fshape is not None and self.lambda_sz > 0:
            #aux = tsz_prior_aux_bce(logits, x, y, self.fshape)
            #loss = loss + self.lambda_sz * aux
            #print(f"[DEBUG] step={self.global_step} aux={aux.item():.6f}")



        loss = self.criterion(logits, y)

        # --- adaptive SZ prior: warm-up + soft-min across multiple localizations ---
        if self.fshape is not None and self.lambda_sz > 0:
        # плавный разгон λ, чтобы приор не «перетягивал» обучение в начале
            eff_lambda = self.lambda_sz * min(
                1.0, self.global_step / (self.lambda_warmup_steps + 1e-9)
            )
            if eff_lambda > 0:
                # считаем aux для нескольких «масштабов» (frac) и берём soft-min
                #aux_list = [
                   # _tsz_aux_for_frac(logits, x, y, self.fshape, frac)
                   # for frac in self.sz_fracs
                #]


                aux_list = [
                    _tsz_aux_for_frac(logits, x, y, self.fshape, frac, sz_channel_idx=self.sz_channel_idx)
                    for frac in self.sz_fracs
                ]


                # soft-min: -τ * log Σ exp(-aux/τ)
                tau = 0.1
                stacked = torch.stack(aux_list)                 # [K], по одному скаляру на frac
                softmin_aux = -tau * torch.logsumexp(-stacked / tau, dim=0)

                loss = loss + eff_lambda * softmin_aux
                # опциональный лог
                # print(f"[DEBUG] step={self.global_step} aux_softmin={softmin_aux.item():.6f} eff_lambda={eff_lambda:.3f}")
        # --- end adaptive SZ prior ---





  


        assert logits.shape[1] == 1, logits.shape

        probs = torch.sigmoid(logits)
        outputs = (probs > IS_CLUSTER_THRESHOLD).float()

        acc = (outputs == y).float().mean().cpu().numpy()

        return logits, outputs, y, loss, acc

    def cache_states(self) -> dict:
        """Caches the current states of the model and optimizer.

        Returns:
            dict: Dictionary containing model and optimizer states.
        """
        cache_dict = {
            "model_state": deepcopy(self.model.state_dict()),
            "optimizer_state": deepcopy(self.optimizer.state_dict()),
        }

        return cache_dict

    def rollback_states(self) -> None:
        """Rolls back the model and optimizer to the cached states."""
        self.model.load_state_dict(self.cache["model_state"])
        self.optimizer.load_state_dict(self.cache["optimizer_state"])

    def find_lr(
        self,
        min_lr: float = 1e-6,
        max_lr: float = 1e-1,
        num_lrs: int = 20,
        smoothing_window: int = 30,
        smooth_beta: float = 0.8,
    ) -> float:
        """Finds the optimal learning rate using a range test.

        Args:
            min_lr (float, optional): Minimum learning rate. Defaults to 1e-6.
            max_lr (float, optional): Maximum learning rate. Defaults to 1e-1.
            num_lrs (int, optional): Number of learning rates to test. Defaults to 20.
            smoothing_window (int, optional): Window size for smoothing. Defaults to 30.
            smooth_beta (float, optional): Beta value for loss smoothing. Defaults to 0.8.

        Returns:
            float: Optimal learning rate.
        """
        lrs = np.geomspace(start=min_lr, stop=max_lr, num=num_lrs)
        logs = {"lr": [], "loss": [], "avg_loss": []}
        avg_loss = None
        model, optimizer = self.model, self.optimizer

        model.train()


        #добавил
        saved_lambda = self.lambda_sz
        self.lambda_sz = 0.0
        #добавил



        print("\n\nFinding optimal learning rate...")
        for idx, (lr, batch) in enumerate(zip(lrs, self.train_dataloader)):
            if idx >= num_lrs:
                break  # Stop after num_lrs steps

            # Apply new lr
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr

            # Train step
            *_, loss, _ = self.compute_all(batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss = loss.cpu().detach().numpy()

            # Calculate smoothed loss
            if avg_loss is None:
                avg_loss = loss
            else:
                avg_loss = smooth_beta * avg_loss + (1 - smooth_beta) * loss

            # Store values into logs
            logs["lr"].append(lr)
            logs["avg_loss"].append(avg_loss)
            logs["loss"].append(loss)

            # Print progress in one line
            sys.stdout.write(
                f"\rStep {idx + 1}/{num_lrs} | LR: {lr:.2E} | Loss: {loss:.4f} | Avg Loss: {avg_loss:.4f}"
            )
            sys.stdout.flush()

        print("\nFinished finding learning rate.")

        # Compute the logarithm of learning rates
        log_lrs = np.log10(logs["lr"])

        smoothed_losses = savgol_filter(
            logs["loss"], window_length=smoothing_window, polyorder=2
        )

        # Compute the derivative of the smoothed loss with respect to log_lr
        loss_derivatives = np.gradient(smoothed_losses, log_lrs)

        # Find the index where the derivative is minimum (most negative)
        optimal_idx = np.argmin(loss_derivatives)
        optimal_lr = logs["lr"][optimal_idx]

        print(f"\nOptimal learning rate: {optimal_lr:.6e}")

        logs.update({key: np.array(val) for key, val in logs.items()})

        plt.figure(figsize=(10, 6))

        plt.plot(logs["lr"], logs["loss"], label="Loss")
        plt.plot(logs["lr"], smoothed_losses, label="Smoothed loss")
        plt.axvline(
            x=optimal_lr,
            color="r",
            linestyle="--",
            label=f"Optimal LR: {optimal_lr:.2E}",
        )
        plt.xscale("log")
        plt.xlabel("Learning Rate")
        plt.ylabel("Loss")
        plt.title("Learning Rate Finder")
        plt.grid(True)

        # Mark the optimal learning rate
        # plt.axvline(x=optimal_lr, color='r', linestyle='--', label=f'Optimal LR: {optimal_lr:.2E}')
        plt.legend()
        plt.show()
        self.rollback_states()

        for param_group in optimizer.param_groups:
            param_group['lr'] = optimal_lr

        self.lambda_sz = saved_lambda #добавил
        
        return optimal_lr


class Predictor:
    """Predictor class for evaluating models on test data."""

    def __init__(self, model: nn.Module, device):
        """
        Args:
            model (nn.Module): Trained PyTorch model.
            device (str): Device to run predictions on.
        """
        self.model = model
        self.model.eval()

        self.device = device

    def predict(self, dataloader: DataLoader) -> pd.DataFrame:
        """Generates predictions for the given DataLoader.

        Args:
            dataloader (DataLoader): DataLoader containing test data.

        Returns:
            pd.DataFrame: Predictions with true labels and additional metadata.
        """
        y_pred, y_prob, descriptions = [], [], []

        print("\nPredicting...")
        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader, start=1):
                probs, outputs = self.compute_all(batch)

                y_pred.extend(outputs.data.cpu().numpy().ravel())
                y_prob.extend(probs.data.cpu().numpy().ravel())
                descriptions.append(pd.DataFrame(batch["description"]))

                sys.stdout.write(
                    f"\rBatch {batch_idx}/{len(dataloader)} | Predictions collected: {len(y_pred)}"
                )
                sys.stdout.flush()
                torch.cuda.empty_cache()
                gc.collect()

        print("\nPrediction complete.")

        predictions = pd.DataFrame(
            np.array([np.array(y_pred), np.array(y_prob)]).T,
            columns=["y_pred", "y_prob"],
        ).reset_index(drop=True)

        description_frame = pd.concat(descriptions).reset_index(drop=True)

        predictions = pd.concat([predictions, description_frame], axis=1)
        predictions = predictions.set_index("idx")
        predictions.index = predictions.index.astype(int)

        return predictions

    def compute_all(self, batch: dict) -> tuple:
        """Computes logits and outputs for a batch.

        Args:
            batch (dict): Input batch.

        Returns:
            tuple: Logits and outputs.
        """

        x = batch["image"].to(self.device)

        logits = self.model(x)

        probs = torch.sigmoid(logits)
        outputs = (probs > 0.5).float()

        return probs, outputs
