# Face recognition on the OpenMV N6

On-device face recognition with my own metric learning model, running on the NPU of the [OpenMV N6](https://openmv.io) camera. BlazeFace from the firmware finds the face. My network turns it into a 128-dimensional embedding, and the camera compares it with a small gallery of known people. Adding a new person needs no retraining.

I built this for the course *Practice in Embedded System Design* at the South China University of Technology (SCUT). The course also included a hardware part: an LED display, a speaker and an SPI NAND flash designed for the I/O headers of the N6.

![Pipeline](docs/pipeline.png)

## Results

| | |
|---|---|
| Model | FaceNet-slim with GAP head, INT8 |
| Size | 0.66 MB |
| Parameters / compute | 0.49 M / 98 M MACs |
| Verification accuracy (300 unseen identities) | 0.854 (INT8), 0.852 (FP32) |
| Embedding time on the NPU | ~10 ms |
| Full pipeline on the camera | 28.7 fps per frame, 16–19 fps with the 3-second decision window |

In a live test with my own face in the gallery, my face scored 0.74 to 0.99 and other faces at most 0.69. The camera uses a threshold of 0.73.

![Live recognition](docs/live_stills.jpg)

## How it works

1. **Detection.** BlazeFace runs on the NPU and returns a box for each face.
2. **Crop.** The face is cut out with an extra margin and scaled to 112 × 112.
3. **Embedding.** My network (INT8, NPU) produces a 128-dimensional vector.
4. **Matching.** The camera averages the embeddings over three seconds and compares the mean with the gallery by cosine similarity. Above the threshold it shows the name, otherwise "unknown".

To enroll a person, the camera averages 800 frames while the person moves the head and stores the result as JSON in `/flash`.

## Training

- Dataset: CASIA-WebFace (490,623 images, 10,572 identities), split by identity. The last 300 people are only used for evaluation.
- Loss: ArcFace (s = 32, m = 0.4, margin warm-up over two epochs).
- Optimiser: SGD with momentum 0.9, learning rate 0.02 with warm-up and cosine decay, batch size 128, 10 epochs, mixed precision.
- Hardware: laptop with an RTX 4060, about 8 minutes per epoch.

![Training curves](docs/training_curves.png)

| Network | Head | MACs | Verification | Runs on the NPU |
|---|---|---|---|---|
| FaceNet-big | 7 × 7 GDC | 219 M | 0.911 | no, board reset |
| FaceNet-slim | 7 × 7 GDC | 98 M | 0.904 | no, board reset |
| FaceNet-slim | GAP, β = 0 | 98 M | 0.854 | yes |

The first two networks reset the board at the first inference. I tested every building block separately on the camera (`camera/npu_tests`), and only the 7 × 7 global depthwise convolution crashed. With global average pooling the model runs. The GAP model first put all embeddings into a narrow cone (best threshold 0.94); setting the bias of the last BatchNorm to zero after training fixed this.

## Deployment

1. Export from PyTorch to ONNX with an NHWC input (the camera delivers channels last).
2. Static INT8 quantisation with onnxruntime (QDQ, per channel, MinMax, 300 calibration images).
3. Open the ROMFS editor in the OpenMV IDE and add the INT8 model. The IDE converts it with ST Edge AI for the NPU, in place, so work on a copy.
4. Load it on the camera with `ml.Model("/rom/<name>.onnx")`.

Tested with OpenMV firmware 5.0.1.

## Repository

```
camera/npu_tests/   building-block tests that found the NPU crash
models/             final model (FP32 and INT8 ONNX)
pc_demo/            webcam demo on the PC with the INT8 model
training/           training notebook (PyTorch)
docs/               figures
```

The camera script for the live recognition follows soon.

## Hardware part (course project 1)

| Circuit | Pins | Parts |
|---|---|---|
| LED display | I2C2: P4 (SCL), P5 (SDA) | 4.7 kΩ pull-ups |
| Speaker | PWM: P9 (TIM17) | BC337 low-side switch, 470 Ω base, 27 Ω series, freewheeling diode, supplied from RAW |
| SPI NAND flash (W25N01GV) | SPI2: P0–P3 | 10 kΩ pull-ups on /WP and /HOLD, 100 nF decoupling |

![Schematic](docs/schematic_full.jpg)

## Limitations

- No liveness detection: a photo of an enrolled person on a phone screen is accepted.
- Enrolling from a phone screen works worse than enrolling live.
- One face per frame.
- The live test only included a few people.

## License

The code is under the MIT license. The model was trained on CASIA-WebFace, which is only licensed for non-commercial research, so the model files are for non-commercial use only. The dataset is not included; download it yourself and place it in `casia-webface/`.
