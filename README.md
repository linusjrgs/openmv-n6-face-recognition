# Face recognition on the OpenMV N6

On-device face recognition with my own metric learning model, running on the NPU of the [OpenMV N6](https://openmv.io) camera. BlazeFace from the firmware finds the faces. My network turns each face into a 128-dimensional embedding, and the camera compares it with a small gallery of known people. Several faces are recognised at the same time, and adding a new person needs no retraining.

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
| Full pipeline on the camera | about 31 fps on average |

### Live tests

**Library, daylight.** With only my face in the gallery and a threshold of 0.73, the camera decided for "Linus" with scores from 0.74 to 0.99, and the "unknown" decisions had scores up to 0.69. The photos on the phone are also me.

![Live recognition in the library](docs/live_stills.jpg)

**Dorm room, dark with backlight.** The camera starts with an empty gallery and shows "unknown". A timer starts the enrollment five seconds after the start of the script, and from then on the camera recognises me.

![Enrollment in the dorm](docs/dorm_enrollment.jpg)

Several faces are tracked at the same time, and each one gets its own decision. Here I am recognised, while a face on my phone that is not in the gallery stays "unknown" (0.37 to 0.39).

![Two faces at once](docs/two_faces.jpg)

The other faces in the dorm test are AI-generated images from [thispersondoesnotexist.com](https://thispersondoesnotexist.com).

## How it works

1. **Detection.** BlazeFace runs on the NPU and returns a box for each face (up to three).
2. **Tracking.** Each box is matched to the closest box of the previous frame, so every face keeps its own track. A track is dropped when its face is gone for 0.5 s.
3. **Crop.** The face is cut out with a small margin and scaled to 112 × 112.
4. **Embedding.** My network (INT8, NPU) produces a 128-dimensional vector, about 10 ms per face.
5. **Matching.** Each track averages its embeddings over one second and compares the mean with the gallery by cosine similarity. A name is shown only if the best match is above 0.8 and at least 0.05 better than the second best, otherwise "unknown".

To enroll a person, set `NAME` and `ENROLL = True` in `face_cam.py`. The enrollment starts five seconds after the start of the script and needs exactly one face in the picture (pressing the SW button on the board also starts it). The camera averages 150 frames while the person moves the head and stores the result as JSON in `/flash`.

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
camera/face_cam.py  live recognition on the camera (MicroPython)
camera/npu_tests/   building-block tests that found the NPU crash
models/             final model (FP32 and INT8 ONNX)
pc_demo/            webcam demo on the PC with the INT8 model
training/           training notebook (PyTorch)
docs/               figures
```

## Hardware part 

| Circuit | Pins | Parts |
|---|---|---|
| LED display | I2C2: P4 (SCL), P5 (SDA) | 4.7 kΩ pull-ups |
| Speaker | PWM: P9 (TIM17) | BC337 low-side switch, 470 Ω base, 27 Ω series, freewheeling diode, supplied from RAW |
| SPI NAND flash (W25N01GV) | SPI2: P0–P3 | 10 kΩ pull-ups on /WP and /HOLD, 100 nF decoupling |

![Schematic](docs/schematic_full.jpg)

## Limitations

- No liveness detection: a photo of an enrolled person on a phone screen is accepted.
- Enrolling from a phone screen works worse than enrolling live.
- With only one person in the gallery, a similar-looking face can get above the threshold, because there is no second match to compare with.
- The live tests only included a few people.

## License

The code is under the MIT license. The model was trained on CASIA-WebFace, which is only licensed for non-commercial research, so the model files are for non-commercial use only. The dataset is not included; download it yourself and place it in `casia-webface/`.
