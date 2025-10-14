# galaxyHackers

## Installating Dependencies (UNIX)

We assume that Python 3.10+ is installed on your system, and you have Poetry installed for dependency management.

### Set Up Virtual Environment

1. Navigate to the project directory:
    ```bash
    cd galaxyHackers
    ```

### Installing Dependencies 

#### Option 1: using Poetry 2.0.0+

1. Enter the Poetry environment:
    ```bash
    poetry env activate
    ```

2. Install the project dependencies:
    ```bash
    poetry install
    ```

#### Option 2: using `pip`

If Poetry doesn't suit your needs or it fails to fetch all required libraries, you can use `pip` to install all dependencies.

1. (Optional) Set up and activate the virtual environment:
    ```bash
    python3.10 -m venv venv
    source ./venv/bin/activate
    ```

2. Install the necessary packages using `pip`:
    ```bash
    pip install torch torchvision timm torch_optimizer tqdm
    pip install numpy pandas matplotlib scikit-learn Pillow
    pip install astropy astroquery pixell dynaconf wget
    pip install comet_ml h5py ultralytics
    ```

## Training Models

Once dependencies are installed, you can start training the models.

Train a model by running the `main.py` script:


    python3 -m galaxy.main --models MODEL_NAME --epochs NUM_EPOCH --data DATASET

Available flags:


```--models``` : The name of the model(s) you wish to train.
    
    Available options: 
    - Baseline
    - ResNet18
    - EfficientNet
    - DenseNet
    - SpinalNet_ResNet
    - SpinalNet_VGG
    - ViTL16
    - AlexNet_VGG
    - CNN_MLP
    - YOLO12n
    - YOLO12s
    - YOLO12m
    - YOLO12l
    - YOLO12x

    Default: all except YOLO12s and YOLO12l

```--epochs```: The number of epochs for training.

    Default: 5


```--mm```: The momentum you wish to use in your optimizer (relevant if you use SGD or RMSprop).

    Default: 0.9


```--optimizer```: The optimizer you wish to use in training. 

    Available options: 
    - Adam 
    - SGD
    - Rprop
    - NAdam
    - RAdam
    - AdamW
    - RMSprop
    - DiffGrad

    Default: AdamW

```--repoptimizer```: Pass this flag if you want to wrap the chosen optimizer using RepOptimizer. 
> For more information see [Re-parameterizing Your Optimizers rather than Architectures](https://www.kaggle.com/datasets/josephinelsy/spotify-top-hit-playlist-2010-2022)

> [!IMPORTANT] 
> Only one optimizer can be passed in command-line.

```--segment```: Pass this flag if you want to apply the trained models to get segmentation maps.


```--data```: The dataset that you want to download for training. 
>In case script fails to download dataset, it will address unWISE survey website (for Russia available with VPN only).

    Available options: 
    - WISE
    - ACT

    Default: WISE

```Learning rate``` is found automatically using LR range test, so it is not passed using command-line.
> For more information see
> [A disciplined approach to neural network hyper-parameters: Part 1 -- learning rate, batch size, momentum, and weight decay](https://arxiv.org/abs/1803.09820)

### Running Multiple Models Simultaneously

You can run several models simultaneously with the same optimizer and learning rate. 

---

### Example Commands

**Single model training**:
```bash
python3 -m galaxy.main --models YOLO --epochs 5 --data ACT --segment
```

**Multiple models training**:
```bash
python3 -m galaxy.main --models AlexNet_VGG ResNet18 --epochs 20 --data WISE --segment
```
```bash

python3 -m galaxy.main --models --epochs 20 --data WISE --segment
```

Full documentation can be viewed [here](https://pelancha.github.io/galaxyHackers/topics/installation.html).
