"""Script to train and evaluate models with optional segmentation."""

import argparse
import gc
import os
import sys

from galaxy.utils import util
import torch
import torch.nn as nn
import torch.optim as optim
import torch_optimizer 


from galaxy.train import _sz_fshape #добавленный!!!

#from comet_ml import Experiment

##добавленный:

# безопасный импорт Comet: код будет работать и без установленного comet_ml
try:
    from comet_ml import Experiment
    _COMET_AVAILABLE = True
except Exception:
    Experiment = None
    _COMET_AVAILABLE = False

    ##добавленный.

from torch.optim.lr_scheduler import ExponentialLR

from galaxy.utils import repoptimizer
from galaxy.config import settings

torch.manual_seed(settings.SEED)


parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

from galaxy import data, metrics, segmentation, train
from galaxy.config import settings
from galaxy.models import (
    alexnet_vgg,
    baseline,
    densenet,
    effnet,
    resnet18,
    spinalnet_resnet,
    spinalnet_vgg,
    vitL16,
    cnn_mlp,
    yolo_class,
)


all_models = [
    ("Baseline", baseline),
    ("ResNet18", resnet18),
    ("EfficientNet", effnet),
    ("DenseNet", densenet),
    ("SpinalNet_ResNet", spinalnet_resnet),
    ("SpinalNet_VGG", spinalnet_vgg),
    ("ViTL16", vitL16),
    ("AlexNet_VGG", alexnet_vgg),
    ("CNN_MLP", cnn_mlp),
    ("YOLO12n", yolo_class),
    ("YOLO12s", yolo_class),
    ("YOLO12m", yolo_class),
    ("YOLO12l", yolo_class),
    ("YOLO12x", yolo_class)
]

all_optimizers = [
    ("SGD", optim.SGD),
    ("Rprop", optim.Rprop),
    ("Adam", optim.Adam),
    ("NAdam", optim.NAdam),
    ("RAdam", optim.RAdam),
    ("AdamW", optim.AdamW),
    # ('Adagrad', optim.Adagrad),
    ("RMSprop", optim.RMSprop),
    # ('Adadelta', optim.Adadelta),
    ("DiffGrad", torch_optimizer.DiffGrad),
    # ('LBFGS', optim.LBFGS)
]

available_datasets = [ #PAY ATTENTION: THESE NAMES ARE USED IN COLLECTED DATASETS - CHANGING THEM LEADS TO PROBLEMS
    "WISE",
    "ACT"
]

parser = argparse.ArgumentParser(description="Model training")
parser.add_argument(
    "--models",
    nargs="+",
    default=[
        "Baseline",
        "ResNet18",
        "EfficientNet",
        "DenseNet",
        "SpinalNet_ResNet",
        "SpinalNet_VGG",
        "ViTL16",
        "AlexNet_VGG",
        "CNN_MLP",
        "YOLO12n",
        # "YOLO12s",
        "YOLO12m",
        # "YOLO12l",
        "YOLO12x"
    ],
    help="List of models to train (default: all except YOLO12s and YOLO12l)",
)

parser.add_argument(
    "--epochs", type=int, default=5,
    help="Number of epochs to train (default: 5)"
)

parser.add_argument(
    "--lambda_sz", type=float, default=0.0,
    help="Weight of SZ prior (0.0 disables)"
)


# parser.add_argument(
#     "--lr",
#     type=float,
#     default=0.0001,
#     help="Learning rate for optimizer (default: 0.0001)",
# )
parser.add_argument(
    "--mm", type=float, default=0.9, help="Momentum for optimizer (default: 0.9)"
)
parser.add_argument(
    "--optimizer",
    choices=[name for name, _ in all_optimizers],
    default="AdamW",
    help="Optimizer to use (default: Adam)",
)
parser.add_argument(
    "--segment", action="store_true", help="Run segmentation after training"
)

parser.add_argument(
    "--data",
    choices=[dataset for dataset in available_datasets],
    default="WISE",
    help="Datasets to use for training (default: WISE)"
)

parser.add_argument(
    "--repoptimizer",
    action="store_true",
    help="Use repoptimizer for building optimizer (default: False)"
)

parser.add_argument(
    "--seed",
    type=int,
    default=settings.SEED,
    help=f"Random seed to use (default: {settings.SEED})"
)

args = parser.parse_args()

lambda_sz = args.lambda_sz
print("DEBUG lambda_sz =", lambda_sz)

settings.SEED = args.seed

selected_models = [
    (model_name, model) for model_name, model in all_models if model_name in args.models
]


num_epochs = args.epochs
lr = 0.0001 #set to 1e-3 to initialize optimizer, later optimal lr is found automatically
momentum = args.mm
optimizer_default_name = args.optimizer
dataset = args.data

if args.repoptimizer:
    optimizer_name = f"RepOptim_{optimizer_default_name}"
else:
    optimizer_name = optimizer_default_name



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
datasets, dataloaders, n_in_channels, dataset = data.create_dataloaders(dataset)




#добавленный код
# --- SZ - часть
if args.data.upper() == "ACT":
    act_freqs_hz = [98e9, 150e9]  # частоты
    fshape = _sz_fshape(act_freqs_hz).to(device)
else:
    fshape = None

train_loader = dataloaders[util.DataPart.TRAIN]
val_loader = dataloaders[util.DataPart.VALIDATE]
test_loader = dataloaders[util.DataPart.TEST]

first_batch = next(iter(train_loader))
print("DEBUG: batch['image'].shape =", tuple(first_batch["image"].shape))
print("DEBUG: batch['label'].shape =", tuple(first_batch["label"].shape))

#test_sample_loader = dataloaders[util.DataPart.TEST_SAMPLE]
#добавленный код



#experiment = Experiment(
#    api_key=settings.COMET_API_KEY,
#    project_name="cluster-search",
#    workspace=settings.COMET_WORKSPACE,
#    auto_param_logging=False,
#)

#experiment.log_parameters(
#    {
#        "models": [name for name, _ in selected_models],
#        "num_epochs": num_epochs,
#        "momentum": momentum,
#        "optimizer": optimizer_name,
#    }
#)


##добавил:

# включаем Comet, только если:
# 1) настроено USE_COMET в settings (или по умолчанию True), и
# 2) пакет comet_ml реально установлен (_COMET_AVAILABLE)
use_comet = bool(getattr(settings, "USE_COMET", True)) and _COMET_AVAILABLE

if use_comet:
    experiment = Experiment(
        api_key=getattr(settings, "COMET_API_KEY", None),
        project_name=getattr(settings, "COMET_PROJECT_NAME", "cluster-search"),
        workspace=getattr(settings, "COMET_WORKSPACE", None),
        auto_param_logging=False,
    )
else:
    # минимальная заглушка с теми же методами
    class DummyExperiment:
        def log_metrics(self, *a, **k): pass
        def log_parameters(self, *a, **k): pass
        def end(self): pass
    experiment = DummyExperiment()

# этот блок остаётся одинаковым — и для Comet, и для заглушки
experiment.log_parameters(
    {
        "models": [name for name, _ in selected_models],
        "num_epochs": num_epochs,
        "momentum": momentum,
        "optimizer": optimizer_name,
    }
)

##добавил.


# criterion = nn.CrossEntropyLoss()
# criterion = nn.BCELoss()
criterion = nn.BCEWithLogitsLoss()

results = {}
val_results = {}

# classes = ("Not cluster", "Cluster")

for model_name, model in selected_models:

    print(f"\n\n\nTraining model {model_name}\n")

    if "YOLO12" not in model_name:
        model = model.load_model(in_channels=n_in_channels, n_out_classes=1) 
    else:
        model = model.load_model(in_channels=n_in_channels, n_out_classes=1, model_size=model_name[-1])

    # for param in model.parameters(): #required for yolo
    #     if not param.requires_grad:
    #         param.requires_grad = True

    optimizer_class = dict(all_optimizers)[optimizer_default_name]

    if args.repoptimizer:
        optimizer = repoptimizer.build_optimizer(model, optimizer_class, lr, momentum)
        scheduler = None
    else:
        if optimizer_name in ["SGD", "RMSprop"]:
            optimizer = optimizer_class(model.parameters(), lr=lr, momentum=momentum)
        else:
            optimizer = optimizer_class(model.parameters(), lr=lr)
        scheduler = ExponentialLR(optimizer, gamma=0.8)

    trainer = train.Trainer(
        model_name=model_name,
        model=model,
        criterion=criterion,
        optimizer_name=optimizer_name,
        optimizer=optimizer,
        lr_scheduler=scheduler,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        experiment=experiment,
        fshape=fshape, #добавленный!!!
        lambda_sz=lambda_sz #добавленный!!!
    )

    trainer.find_lr(1e-6, 0.01, 70)

    util.save_optimizer_hyperparameters(optimizer, model_name, optimizer_name, settings.SEED)

    try:
        train_table_data, val_table_data = trainer.train(num_epochs)

    finally:

        predictions, *_ = trainer.test(test_loader)
        metrics.modelPerformance(
            model_name,
            optimizer_name,
            predictions,
            # classes,
            train_table_data,
            val_table_data
        )

        # if test_sample_loader:
        #     test_sample_predictions, *_ = trainer.test(test_sample_loader)
        #     metrics.modelPerformance(
        #         model_name=model_name,
        #         optimizer_name=optimizer_name,
        #         predictions=test_sample_predictions,
        #         classes=classes,
        #     )
        #     test_sample_predictions.to_csv(
        #         os.path.join(
        #             settings.PREDICTIONS_PATH,
        #             f"test_sample_predictions_{model_name}.csv",
        #         ),
        #         index=False,
        #     )


metrics.combine_metrics(selected_models, optimizer_name)
experiment.end()

del model
torch.cuda.empty_cache()
gc.collect()

if args.segment:
    for model_name, model in selected_models:
        segmentation.create_segmentation_plots(
            model, 
            model_name, 
            dataset,
            n_in_channels=n_in_channels, 
            num_epochs=num_epochs,
            optimizer_name=optimizer_name
        )
