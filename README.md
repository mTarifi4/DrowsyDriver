# DrowsyDriver

A deep learning model that classifies whether a driver's eye is open or closed from a short sequence of camera
frames: the core of a drowsiness alert.

![Pipeline: five eye frames pass through VGG16, an LSTM and a dense classifier](docs/pipeline.svg)

## Why it matters

Drowsy driving causes tens of thousands of crashes a year in the United States alone
([NHTSA](https://www.nhtsa.gov/risky-driving/drowsy-driving)). A camera watching the driver's eyes can warn them
before they fall asleep, but only if it can tell a normal blink, where the eye closes for a moment, from the eye
staying closed. A model that looks at one image at a time can't make that distinction. DrowsyDriver looks at a
sequence of frames instead.

## How it works

1. **Frames in.** The input is a window of 5 consecutive infrared eye images.
2. **A convolutional neural network (CNN) reads each frame.** VGG16, pretrained on ImageNet and kept frozen, turns
   every frame into a feature vector. This is transfer learning: the network already knows how to describe edges,
   shapes and textures, so only the small layers after it need training.
3. **A long short-term memory (LSTM) network reads the sequence.** An LSTM with 50 units reads the 5 feature
   vectors in order, so it can recognize how the eye's state changes across the window.
4. **A classifier makes the call.** Dropout (0.5), a 64-unit dense layer and a sigmoid output give the probability
   that the eye is open in the latest frame. The model is compiled with the Adam optimizer and binary
   cross-entropy loss.

The intended next step, not built yet, is the alert itself: warn the driver when the eye stays closed for several
consecutive frames.

### Data

The model is built for the [MRL Eye dataset](http://mrl.cs.vsb.cz/eyedataset): infrared close-ups of the eyes of
37 people, one folder per person (`s0001` to `s0037`). Each file name encodes its annotations, and the loader reads
the eye state from character 16 (`0` closed, `1` open). Frames are sorted, grouped into sliding windows of 5, and
each window is labelled with the state of its last frame. The windows are split 80/20 into training and test sets.

## Project status

The data pipeline and the model architecture are written. **The model has not been trained or evaluated yet**,
so there are no accuracy results. Before training, these need fixing:

- **Input size.** The loader produces 32×32 grayscale frames, but the VGG16 model expects 224×224 frames with 3
  color channels. The two need to agree, for example by resizing to 224×224 and repeating the gray channel.
- **Windows across people.** Windows are built over all subjects' files joined together, so a few windows mix
  frames from two people.
- **Train/test leakage.** Overlapping windows from the same person can land in both sets. Splitting by person
  would give an honest test score.

## Run it

Needs Python 3.10 or newer.

```sh
pip install -r requirements.txt
python main.py /path/to/mrlEyes_2018_01   # load the dataset and print the train/test split
python model.py                           # build the model and print its summary
```

## Repository layout

| File | Purpose |
| --- | --- |
| `data_loader.py` | `EyeStateDataLoader`: reads the images, labels them and builds the 5-frame windows |
| `model.py` | The VGG16 + LSTM model |
| `main.py` | Loads the dataset and reports the split |
| `docs/pipeline.svg` | The pipeline diagram above |

## Team

A team project by [Mahmoud Tarifi](https://github.com/mTarifi4) and [kasim23](https://github.com/kasim23), 2023.
