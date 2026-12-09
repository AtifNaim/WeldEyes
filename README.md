# WeldEyes: Edge AI Weld Inspection

**An AI system that inspects welds on a production line in real time, running entirely on an edge device beside the line.**
Two industrial cameras watch four weld zones; a YOLO classifier on a Hailo-8L NPU labels each one **PASS**, **DEFECT** or **WAITING (empty)**, and workers can retrain and redeploy the model from the touchscreen with one button.

Final-year project, Universiti Malaysia Pahang Al-Sultan Abdullah (UMPSA), developed with LSF Technology.

![WeldEyes poster](docs/poster.png)

---

## Results

| Measure | Result |
| --- | --- |
| Overall accuracy | **92%** (69 / 75 test images, 5 independent train-and-test runs) |
| Defect precision | **95%**: of the welds the model called DEFECT, 95% really were |
| Defect recall | 80% (20 / 25 defects caught) |
| Inference | Real time on the Hailo-8L NPU, 5-frame majority vote per weld zone |
| One-button model update | Train on device (27 min full run) → convert on server (≈ 9 min) → live on NPU, **no reboot** |

## Features

- **Live inspection** of 4 weld zones from 2 USB industrial cameras on an industrial touchscreen.
- **Edge AI**: YOLO26n-cls compiled to Hailo `.hef` and run on the Hailo-8L NPU, with automatic CPU fallback.
- **Data collection on the line**: workers label new images with PASS / DEFECT / EMPTY buttons under each zone.
- **Incremental fine-tuning (transfer learning)**: updates the current model with only the new images plus a small replay sample of old ones, so it does not forget earlier weld types.
- **Quality gate**: every update is tested on a fixed hold-out set; a model that misses more defects is rejected automatically.
- **Secure compile server**: Dockerised FastAPI service with API-key authentication converts PyTorch `.pt` models to Hailo `.hef`, with retries, job queue and rollback.
- **ROI drift auto-correction**: OpenCV template matching on fixed anchor patches keeps the inspection boxes on the welds if a camera is bumped.
- **Audit trail**: every inspection is saved with the crops from both cameras; operators can report AI mistakes for review.

## Architecture

![System architecture](docs/architecture.png)

![Model update flow](docs/model_update_flow.png)

## Hardware

| Part | Model |
| --- | --- |
| Edge AI controller | IRIV EdgeAI CM5 (Raspberry Pi Compute Module 5) |
| AI accelerator | Hailo-8L NPU |
| Cameras | 2 × USB 3.0 industrial camera, 2 MP, CS adjustable lens |
| Display | Edatec industrial touchscreen |
| Compile server | Any x86 Linux machine with Docker (Hailo Dataflow Compiler is x86-only) |

## Tech stack

Python · Flask · FastAPI · OpenCV · Ultralytics YOLO (PyTorch) · ONNX · Hailo Dataflow Compiler 3.34 · HailoRT · Docker · systemd · HTML / CSS / JavaScript

## Screenshots

| AI OPERATOR (live inspection) | DATA COLLECTION (ROI drift calibrated) |
| --- | --- |
| ![AI operator](docs/screenshots/ai_operator.png) | ![Data collection](docs/screenshots/data_collection_roi_calibrated.png) |

**DATASET AUDIT & TRAINING**: training folders, inspection logs, and the DEVELOP AI MODEL / FULL RETRAIN buttons

![Dataset audit](docs/screenshots/dataset_audit.png)

**After one button press**: the new model was trained, converted on the server and loaded onto the NPU automatically

![Update success](docs/screenshots/model_update_success.png)

## Repository layout

```
iriv/
  Master.inspection.py           Flask app: cameras, ROI drift, NPU inference, UI, training, compile client
  compile_server.example.json    Copy to compile_server.json and add your key (never commit the real one)
  training_config.example.json   Optional training settings
compile_server/
  server_api.py                  FastAPI compile service (API key, job queue, per-job folders)
  compile_script.sh              .pt → ONNX → HAR → quantise → .hef
  weldeyes.env.example           API key file template
accuracy_test/                   Scripts used for the 5-run accuracy evaluation
docs/                            Poster, diagrams, screenshots
```

## Running it

**IRIV (edge device)**

1. Install HailoRT for Raspberry Pi (`sudo apt install hailo-all`) and `pip install -r requirements.txt`.
2. Put training images in `dataset_shared/{pass,defect,waiting}/`.
3. Copy `iriv/compile_server.example.json` to `compile_server.json` and fill in your server address and key.
4. Run `python3 Master.inspection.py --input1 /dev/video0 --input2 /dev/video2 --port 5001` and open `http://localhost:5001`.

**Compile server (x86)**

1. Build a Docker image with Python 3.10, Ultralytics, FastAPI, Uvicorn and the Hailo Dataflow Compiler wheel (from the Hailo Developer Zone).
2. Create `weldeyes.env` from the example with `openssl rand -hex 32`.
3. Run the container with `--restart unless-stopped`, mapping a host port to 8000 and mounting `server_api.py`, `compile_script.sh` and a `jobs/` folder.

The training images, trained models and factory data belong to the industry partner and are not included.

## Author

**Muhammad Atif Naim**, Universiti Malaysia Pahang Al-Sultan Abdullah (UMPSA)
