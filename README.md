# Steel Surface Defect Classification with a CNN
**[Try the live demo](https://krishan-steel-defect-classification.streamlit.app/)**

A small CNN (98k parameters, PyTorch) that sorts photos of hot-rolled steel into 6 defect types, plus a test of **whether its high accuracy survives darker, noisier or blurrier photos**.

![Example images](results/samples.png)

## Main findings

- The CNN reaches **98.8% ± 0.2** test accuracy. A pretrained ResNet18, over 100× larger, reaches 99.8% ± 0.3.
- **The dataset has a brightness shortcut.** A random forest that sees only each image's brightness histogram already gets 94.3%, but falls to 18.8% on brighter photos (random guessing is 16.7%).
- **Augmentation looks useless on clean photos (98.8% vs 98.9% without it), yet matters a lot on brighter ones: 91.7% vs 59.5%.**
- **Noise breaks every model.** Even light noise drops the CNN to 35.2%.

## Results

Mean ± standard deviation over 3 training runs, 270 test images.

| Model | Parameters | Clean | Darker (×0.5) | Brighter (+0.3) | Light noise (0.05) | Light blur (σ=1) |
|---|---|---|---|---|---|---|
| Random forest on brightness histogram | – | 94.3 ± 0.2 | 41.1 ± 0.3 | 18.8 ± 0.6 | 56.7 ± 0.6 | 81.9 ± 0.3 |
| **CNN (full)** | 98,166 | **98.8 ± 0.2** | 89.3 ± 1.1 | 91.7 ± 0.2 | 35.2 ± 0.8 | 69.9 ± 2.1 |
| CNN, no augmentation | 98,166 | 98.9 ± 0.3 | 84.8 ± 1.1 | 59.5 ± 3.8 | 29.9 ± 1.7 | 54.8 ± 4.7 |
| CNN, no dropout | 98,166 | 98.8 ± 0.2 | 87.8 ± 3.5 | 90.5 ± 2.5 | 30.1 ± 6.6 | 69.4 ± 3.5 |
| ResNet18, pretrained on ImageNet | 11,179,590 | 99.8 ± 0.3 | 96.5 ± 2.1 | 93.2 ± 1.4 | 63.6 ± 3.2 | 60.2 ± 3.3 |

![Robustness](results/robustness.png)

**Errors:** all 10 mistakes across the 3 CNN runs are between *Pitted* and *Inclusion*. Three pitted images are wrong in every run.

![Mistakes](results/mistakes.png)

**Grad-CAM** gives a rough view of the regions behind each prediction. It lands on the visible defect for the scratch and inclusion examples, and is more spread out for texture defects like crazing.

![Grad-CAM](results/gradcam.png)

## Method

- **Data:** NEU surface defect database, 1,800 grayscale 200×200 images, 300 per class. One exact duplicate was removed. Stratified split of 1,259 train / 270 validation / 270 test, resized to 128×128.
- **CNN:** 4 × (conv 3×3 → batch norm → ReLU → max pool), global average pooling, dropout 0.3, linear layer.
- **Training:** AdamW, one-cycle learning rate, cross-entropy, 25 epochs (6 for ResNet18). The best epoch is chosen on validation data.
- **Augmentation:** random flips, brightness and contrast changes.

## Limitations

One dataset, one split and a small test set (one image = 0.37 points). The image damage is artificial. Brightness changes are part of the augmentation, so some gain there is expected, although the test shifts are larger than those used in training. Noise and blur were not in the augmentation; adding them is the natural next step.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py                  # demo app, uses the saved model
jupyter notebook steel_defects.ipynb  # full experiment, downloads the data itself
```

The full notebook takes about 35 minutes on a 2-core CPU. It also runs in Google Colab, where a GPU makes it faster.

## Credits

- Data: K. Song and Y. Yan, "A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects", *Applied Surface Science*, 2013. Downloaded from [this GitHub copy](https://github.com/aviralchharia/Surface-Defect-Detection-in-Hot-Rolled-Steel-Strips).
- ResNet18 weights: [timm](https://github.com/huggingface/pytorch-image-models).
