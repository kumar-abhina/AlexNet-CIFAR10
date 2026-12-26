# AlexNet on CIFAR-10

By Abhinav Kumar

This project builds AlexNet in PyTorch, layer by layer, and trains it from scratch to recognize the 10 classes of CIFAR-10.

**It classifies 90.5% of the 10,000 test images correctly.**

![Test images with the predicted class](results/predictions.png)

Random test images with the predicted class and its probability. Wrong predictions are red.

## Results

| | Images | Accuracy | Loss |
|---|---|---|---|
| Validation, best epoch (29) | 5,000 | 90.78% | 0.282 |
| Test | 10,000 | 90.53% | 0.298 |

![Loss and accuracy per epoch](results/training.png)

In the last epochs the training accuracy reaches 97% while the validation accuracy levels off near 91%, so the network overfits a little.

![Confusion matrix of the test images](results/confusion_matrix.png)

Cars are the easiest class (96%) and cats the hardest (81%). The most common mistake is mixing up cats and dogs.

![Filters of the first convolution](results/filters.png)

About half of the filters in the first layer became edge and color detectors. Many others still look like noise.

## The network

| Layer | Details | Output |
|---|---|---|
| Input | 32 x 32 image enlarged to 227 x 227 | 3 x 227 x 227 |
| Convolution 1 | 96 filters, 11 x 11, stride 4; max pooling | 96 x 27 x 27 |
| Convolution 2 | 256 filters, 5 x 5; max pooling | 256 x 13 x 13 |
| Convolution 3 | 384 filters, 3 x 3 | 384 x 13 x 13 |
| Convolution 4 | 384 filters, 3 x 3 | 384 x 13 x 13 |
| Convolution 5 | 256 filters, 3 x 3; max pooling | 256 x 6 x 6 |
| Fully connected 1 | dropout 0.5 | 4096 |
| Fully connected 2 | dropout 0.5 | 4096 |
| Fully connected 3 | one output per class | 10 |

Every layer except the last is followed by ReLU. The network has 58.3 million parameters.

The two main differences from the 2012 paper: batch normalization replaces local response normalization, and the convolutions are not split over two GPUs.

## Training

- **Data:** 45,000 images for training, 5,000 for validation and 10,000 for the test. The test images are used only once, at the end.
- **Augmentation:** random crops and horizontal flips, on the training images only.
- **Optimizer:** SGD with momentum 0.9 and weight decay 0.005. The learning rate starts at 0.005 and falls to zero along a cosine.
- **Length:** 30 epochs with batches of 100, about 15 minutes on an RTX 4080 laptop GPU.

The weights of the best validation epoch are kept.

## Run it

```bash
pip install -r requirements.txt
python train.py
```

The first run downloads CIFAR-10 (about 170 MB) into `data/`. The script saves the weights as `alexnet_cifar10.pth` and the plots in `results/`. For an NVIDIA GPU, install PyTorch with the command from [pytorch.org](https://pytorch.org/get-started/locally/) first.

| Option | Meaning |
|---|---|
| `--test-only` | Test saved weights without training |
| `--weights` | File of the weights |
| `--epochs`, `--batch-size`, `--lr` | Training settings |
| `--data`, `--output-dir` | Folders for the images and the plots |

The weights are not in this repository, because the file (233 MB) is over GitHub's limit.

## Files

- `model.py`: the network
- `train.py`: training, test and plots
- `results/`: plots and the numbers of every epoch

## References

- A. Krizhevsky, I. Sutskever and G. E. Hinton, [ImageNet Classification with Deep Convolutional Neural Networks](https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html), NeurIPS 2012
- The layout of `model.py` follows the tutorial [Writing AlexNet from Scratch in PyTorch](https://www.digitalocean.com/community/tutorials/alexnet-pytorch)
