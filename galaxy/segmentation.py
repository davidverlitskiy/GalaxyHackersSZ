"""Script to create segmentation maps for models.

To create segmentation maps for randomly chosen clusters, random objects and stars use function saveSegMaps().
To create a segmentation map with larger scale for a randomly chosen cluster use function saveBigSegMap().
"""

import gc
import os
import shutil
from enum import Enum
from pathlib import Path
from typing import Generator

from galaxy.utils import util
from torchvision import transforms


import astropy.coordinates as coord
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from astropy import units as u
from matplotlib import cm
from torch.utils.data import DataLoader

import requests
import zipfile
import urllib3

from galaxy import data, grabber, train
from galaxy.config import settings
from galaxy.normalize import normalize
from galaxy.utils.util import DataSurvey, SampleName, SampleName2, MapType, plot_radius, sample_sources, sample_sizes, inherit_columns

torch.manual_seed(settings.SEED)


urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning) # disable ssl warning because of using verify=False


def cleanup_memory(*args) -> None:
    """Cleans up memory by deleting variables and freeing GPU memory.

    Args:
        *args: Variables to be deleted.
    """
    for var in args:
        del var
    torch.cuda.empty_cache()
    gc.collect()

#TODO: in_chnnels, n_out_channels should be passed somehow 
def load_model(
    model: torch.nn.Module, 
    n_in_channels: int, 
    optimizer_name: str, 
    device: torch.device
) -> torch.nn.Module:
    """Loads a trained model with specific weights.

    Args:
        model (torch.nn.Module): The model to be loaded.
        optimizer_name (str): Name of the optimizer used during training.
        device (torch.device): Device to load the model on.

    Returns:
        torch.nn.Module: The loaded model.
    """

    model = model.load_model(in_channels = n_in_channels, n_out_classes = 1)
    weights_name = f"best_weights_{model.__class__.__name__}_{optimizer_name}_seed_{settings.SEED}.pth" #when changing naming, change the respective filename in train.py too
    weights_path = Path(settings.BEST_MODELS_PATH, weights_name)
    loaded_model = torch.load(weights_path, map_location=device)

    model.load_state_dict(loaded_model)
    model = model.to(device)

    return model


def create_sample(
    sample_name: SampleName2,
    dataset: str,
) -> tuple[pd.DataFrame, MapType]:
    """Ensures the segmentation sample exists by downloading or generating it.

    Returns:
        tuple: Sample dataframe and map type.
    """
    if dataset == "WISE":   
        segmentation_config = settings.READY_SEGMENTATION_DATA_CONFIG_WISE
    elif dataset == "ACT":
        segmentation_config = settings.READY_SEGMENTATION_DATA_CONFIG_ACT

    
    sample_description_path = Path(
        settings.SEGMENTATION_SAMPLES_DESCRIPTION_PATH,
        dataset,
        f"{sample_name.value}.csv",
    )

    sample_size = sample_sizes[sample_name]
    map_type, source, _, target_class = sample_sources[sample_name]

    if not sample_description_path.exists():
        try:
            for config in [segmentation_config]:
                data_missing = any(
                    not os.path.exists(os.path.join(settings.SEGMENTATION_SAMPLES_PATH, part.value))
                    for part in config.DATAPARTS
                )
                if data_missing:
                    print(f"\nDownloading ready {config.NAME} data...")
                    response = requests.get(config.URL, stream=True, verify=False)
                    response.raise_for_status()

                    total_length = int(response.headers.get('content-length', 0))
                    downloaded = 0
                    chunk_size = 8192

                    with open(config.ZIP_PATH, "wb") as f:
                        for chunk in response.iter_content(chunk_size=chunk_size):
                            if chunk:
                                f.write(chunk)
                                downloaded += len(chunk)
                                util.bar_progress(downloaded, total_length)
                    print("\nDownload complete.")

                    print(f"\nExtracting ready {config.NAME} data...")
                    with zipfile.ZipFile(config.ZIP_PATH, 'r') as zip_ref:
                        zip_ref.extractall(path=config.OUTPUT_PATH)
                    print("\nExtraction complete.")

                    os.remove(config.ZIP_PATH)
                    print(f"\nZip file with {config.NAME} data removed.")

                    if dataset == "ACT":
                        data_dir_path = Path(config.OUTPUT_PATH, config.RENAME)

                        if os.path.exists(data_dir_path):
                            shutil.rmtree(data_dir_path)

                        os.rename(
                            Path(config.OUTPUT_PATH, config.STORED_NAME), 
                            data_dir_path
                            )


        except Exception as e:
            print("\nDownload failed, generating data...")
            description = pd.read_csv(
                Path(
                    settings.DESCRIPTION_PATH, 
                    dataset,
                    f"{source.value}.csv"), 
                    index_col=0
                    )
            description = description.loc[description["target"] == target_class]

            min_ra, min_dec, max_ra, max_dec = -float("inf"), -float("inf"), float("inf"), float("inf")
            while (
                (max_ra + 30 / 120 > 360)
                or (max_dec + 30 / 120 > 90)
                or (min_dec - 30 / 120 < -90)
                or (min_ra - 30 / 120 < 0)
            ):
                sample = description.sample(sample_size, random_state=settings.SEED)
                max_ra, max_dec = sample["ra_deg"].max(), sample["dec_deg"].max()
                min_ra, min_dec = sample["ra_deg"].min(), sample["dec_deg"].min()

            sample["survey"] = DataSurvey.WISE.value
            sample = inherit_columns(sample)

            sample.to_csv(sample_description_path)

            for idx, row in sample.iterrows():
                map_dir = Path(settings.SEGMENTATION_SAMPLES_PATH, dataset, sample_name.value, str(idx))
                map_dir.mkdir(parents=True, exist_ok=True)
                description_path = Path(map_dir, "description.csv")

                ddos_segmentation_map(
                    map_type=map_type,
                    ra_start=row["ra_deg"],
                    dec_start=row["dec_deg"],
                    map_dir=map_dir,
                    description_path=description_path,
                    already_ddosed=False
                )

    sample = pd.read_csv(sample_description_path)
    return sample, map_type


def grab_surrounding(points_on_radius: int) -> Generator[tuple[int, int], None, None]:
    """Generates surrounding grid points for a given radius.

    Args:
        points_on_radius (int): Radius in grid points.

    Yields:
        tuple[int, int]: Coordinates of grid points.
    """
    for x in range(-points_on_radius, points_on_radius + 1):
        for y in range(-points_on_radius, points_on_radius + 1):
            yield (x, y)

def ddos_segmentation_map(
    map_type: MapType,
    ra_start: float,
    dec_start: float,
    map_dir: Path,
    description_path: Path,
    already_ddosed=False,
    ):
    
    g = grabber.Grabber()
    if not already_ddosed:
        name, idxs, ras, decs = [], [], [], []

        match map_type:
            case MapType.SMALL:
                cycle_step = 0.5  # шаг в 0.5 минуту
                step = cycle_step / 60  # шаг в 0.5 минуту, выражено в градусах
            case MapType.BIG:
                cycle_step = 1  # шаг в 1 минуту
                step = cycle_step / 60  # шаг в 1 минуту, выражено в градусах

        # cluster in centre (0, 0) and its surrounding
        surrounding = grab_surrounding(plot_radius[map_type])
        for i, (x, y) in enumerate(surrounding):
            ra_current = ra_start + step * x
            dec_current = dec_start + step * y

            coords = coord.SkyCoord(
                ra=ra_current * u.degree, dec=dec_current * u.degree, frame="icrs"
            )

            ras.append(coords.ra.degree)
            decs.append(coords.dec.degree)
            idxs.append(i)

            b = coords.galactic.b.degree
            l = coords.galactic.l.degree

            name.append(f"Map {l:.3f}{b:+.3f}")

        map_data = pd.DataFrame(
            {"name": name, "ra_deg": ras, "dec_deg": decs}, index=pd.Index(idxs, name="idx")
        )
        map_data["red_shift"] = np.nan
        map_data["red_shift_type"] = "nan"
        map_data["target"] = 0

        map_data.to_csv(description_path)

        g.grab_cutouts(targets=map_data, output_dir=map_dir)
    
    else:
        map_data = pd.read_csv(description_path)

        g.grab_cutouts(targets=map_data, output_dir=map_dir)


def create_map_dataloader(
    map_dir: Path,
    dataset: str
) -> DataLoader:  # id: 0 for small segmentation maps, 1 - for a big one
    """Creates a dataloader for a segmentation map.

    Args:
        map_type (MapType): Type of the map.
        ra_start (float): Starting RA coordinate.
        dec_start (float): Starting Dec coordinate.
        map_dir (Path): Directory to save the map data.
        survey (str, optional): Survey name. Defaults to None.
        bands (list, optional): List of bands. Defaults to None.
        imgsize_pix (int, optional): Image size in pixels. Defaults to 224.

    Returns:
        DataLoader: Dataloader object for the segmentation map.
    """
    torchvision_mean, torchvision_std = normalize(dataset)

    main_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Normalize(mean=torchvision_mean, std=torchvision_std),
    ])

    description_path = Path(map_dir, "description.csv")

    dataset = data.ClusterDataset(map_dir, 
                                  description_path, 
                                  transform=main_transforms
                                  )

    dataloader = DataLoader(dataset, batch_size=settings.BATCH_SIZE)

    return dataloader


def prepare_sample_dataloaders(
    data: pd.DataFrame, 
    sample_name: SampleName2, 
    dataset: str,
    map_type: MapType
) -> list[tuple[int, DataLoader]]:
    """Prepares dataloaders for segmentation map samples.

    Args:
        data (pd.DataFrame): Data describing the samples.
        sample_name (SampleName2): Name of the sample.
        map_type (MapType): Type of map to generate.

    Returns:
        list[tuple[int, DataLoader]]: List of tuples containing index and dataloader.
    """
    dataloaders = []

    for idx in range(len(data)):
        directory = Path(
            settings.SEGMENTATION_SAMPLES_PATH, dataset, sample_name.value, str(idx)
        )
        dataloader = create_map_dataloader(
            map_dir=directory,
            dataset=dataset
        )

        dataloaders.append((idx, dataloader))

    return dataloaders


def create_segmentation_plot(
    model_name: str,
    optimizer_name: str,
    num_epochs:int,
    predictor: train.Predictor,
    dataset: str,
    sample_name: SampleName2,
    n_cols: int = 5,
) -> None:
    """Creates a segmentation map plot for a given sample.

    Args:
        model_name (str): Name of the model.
        optimizer_name (str): Name of the optimizer used during training.
        predictor (train.Predictor): Predictor for making predictions.
        sample_name (SampleName2): Name of the sample.
        n_cols (int, optional): Number of columns in the plot. Defaults to 5.
    """
    sample, map_type = create_sample(sample_name=sample_name, dataset=dataset)

    dataloaders = prepare_sample_dataloaders(
        data=sample, sample_name=sample_name, dataset=dataset, map_type=map_type
    )

    dataset_predictions = []
    for idx, dataloader in dataloaders:
        preds = predictor.predict(dataloader)
        preds_path = Path(
            settings.SEGMENTATION_SAMPLES_PATH,
            dataset,
            sample_name.value,
            str(idx),
            "predictions.csv",
        )
        preds.to_csv(preds_path)
        dataset_predictions.append(preds)

    y_probs = []
    for preds in dataset_predictions:
        plot_size = int(np.sqrt(len(preds)))
        center = plot_size // 2
        center_idx = center * plot_size + center
        y_probs.append(preds["y_prob"].iloc[center_idx])

    sample["y_prob"] = y_probs

    n_cols = min(n_cols, len(sample))
    n_rows = max(1, (len(sample) + n_cols - 1) // n_cols)

    fig, axes = plt.subplots(nrows=n_rows, ncols=n_cols, figsize=(4 * n_cols, 4 * n_rows))

    for i, (idx, _) in enumerate(dataloaders):
        cur_col = i % n_cols
        cur_row = i // n_cols
        cur_position = (cur_row, cur_col) if n_rows > 1 else cur_col
        cur_ax = axes[cur_position] if len(sample) > 1 else axes

        predictions = dataset_predictions[i]

        subtitle = f"Probability: {sample.loc[int(idx), 'y_prob']:.4f}"
        cur_ax.set_title(subtitle)

        plot_size = plot_radius[map_type] * 2 + 1
        center = plot_size // 2

        im = cur_ax.imshow(
            predictions["y_prob"].values.reshape(plot_size, plot_size),
            cmap=cm.PuBu,
            vmin=0,
            vmax=1,
        )
        cur_ax.axis("off")
        cur_ax.plot(center, center, "o", ms=3, color="red")

    if isinstance(axes, np.ndarray):
        fig.colorbar(
            im,
            ax=axes.ravel().tolist(),
            label="Cluster probability",
            orientation="horizontal",
            aspect=40,
        )
    else:
        fig.colorbar(
            im,
            ax=axes,
            label="Cluster probability",
            orientation="horizontal",
            aspect=40,
        )

    plt.suptitle(
        f"{sample_sources[sample_name][2].value}: model {model_name}, {num_epochs} epochs, optimizer {optimizer_name}, seed {settings.SEED}",
        fontsize="large"
    )

    plt.savefig(
        Path(
            settings.SEGMENTATION_MAPS_PATH,
            f"{map_type}_{model_name}_{optimizer_name}_seed_{settings.SEED}_{sample_name.value}.png",
        )
    )
    plt.close()


def create_segmentation_plots(
    model: torch.nn.Module,
    model_name: str,
    dataset: str,
    n_in_channels: int,
    num_epochs: int,
    optimizer_name: str,
    map_type: MapType = MapType.SMALL,
) -> None:
    """Creates segmentation maps for all samples.

    Args:
        model (torch.nn.Module): The model used for predictions.
        model_name (str): Name of the model.
        optimizer_name (str): Name of the optimizer used during training.
        map_type (MapType, optional): Type of map to generate. Defaults to MapType.SMALL.

    Returns:
        None
    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model = load_model(model, n_in_channels, optimizer_name, device)

    predictor = train.Predictor(model, device=device)

    for sample_name in list(SampleName2):
        create_segmentation_plot(
            model_name=model_name,
            optimizer_name=optimizer_name,
            num_epochs=num_epochs,
            predictor=predictor,
            dataset=dataset,
            sample_name=sample_name,
        )
