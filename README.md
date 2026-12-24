# PeopleFlow — Intelligent People Counting System

PeopleFlow is a computer vision project designed to detect, track, and count people in video footage. Its primary goal is to monitor pedestrian movement, identify entry and exit events, and estimate the number of people inside a monitored area.

The project explores custom deep learning models, object detection, multi-object tracking, and line-crossing algorithms to develop an intelligent people-counting system.

## Features

- **Person Detection:** Detect people in video frames using computer vision models.
- **Custom CNN Detector:** Develop and train a custom PyTorch-based person detection model using manually annotated datasets.
- **YOLO Integration:** Use YOLO-based detection for comparison and experimentation.
- **Object Tracking:** Track detected people across video frames using persistent tracking IDs.
- **Entry and Exit Counting:** Identify people crossing a designated counting line.
- **Occupancy Estimation:** Maintain an estimated count of people inside a monitored area.
- **Video Processing:** Process video footage and generate annotated output.
- **Dataset Management:** Support custom image datasets and YOLO-format annotations.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Custom deep learning model |
| YOLO / Ultralytics | Object detection |
| OpenCV | Image and video processing |
| NumPy | Numerical operations |
| Pandas | Dataset analysis |
| Matplotlib | Visualization |
| ByteTrack | Multi-object tracking |
| CVAT | Manual image annotation |
| FFmpeg | Video frame extraction |
| Git & GitHub | Version control |

## Project Structure

```text
PeopleFlow/
│
├── dataset/
│   ├── frames/
│   ├── annotations/
│   ├── raw_videos/
│   └── test_videos/
│
├── models/
│   ├── peopleflow_custom_detector.pt
│   └── peopleflow_custom_detector.pth
│
├── notebooks/
│   └── peopleflow_custom_detector.ipynb
│
├── scripts/
│   └── auto_annotate.py
│
├── outputs/
│
├── requirements.txt
├── README.md
└── .gitignore
```

*Note: Model checkpoints, datasets, raw videos, and generated outputs may be excluded from Git due to their file sizes.*

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Prarabdhaw/PeopleFlow.git
cd PeopleFlow
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

**Note:** Install the appropriate PyTorch version for your system and hardware if the default installation does not support your configuration.

## Dataset

PeopleFlow uses custom-collected video footage converted into image frames and annotated for person detection.

The dataset includes footage from different pedestrian environments, such as:

- Subway entrances
- Shopping mall walkways
- Pedestrian crossings
- Airport environments
- Walking paths

Annotations follow the YOLO bounding-box format:

```text
class_id x_center y_center width height
```

All coordinates are normalized between 0 and 1.

Class mapping:

```text
0: person
```

## Custom Model Development

PeopleFlow includes an experimental person detector developed using PyTorch.

The custom detector:

- Uses a convolutional neural network (CNN).
- Is trained from scratch using custom annotations.
- Predicts person-centre heatmaps.
- Estimates bounding-box width and height.
- Uses a custom focal heatmap loss and bounding-box regression loss.

The model is intended for experimentation and learning in object detection and computer vision.

## People Tracking and Counting

After detecting people, the system uses multi-object tracking to associate detections across consecutive frames.

The counting pipeline aims to:

1. Detect a person.
2. Assign and maintain a tracking ID.
3. Monitor the person's movement relative to a virtual counting line.
4. Determine whether the person entered or exited.
5. Update the estimated occupancy.

Additional validation is needed to handle occlusion, tracking ID switches, overlapping people, and false crossings.

## Running the Project

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Launch the custom detector notebook:

```powershell
jupyter notebook notebooks/peopleflow_custom_detector.ipynb
```

Run the notebook cells sequentially to inspect the dataset, train the detector, and evaluate predictions.

## Current Development Status

PeopleFlow is an actively developing computer vision project.

Current development areas include:

- Custom dataset collection and annotation.
- Training and evaluating a custom CNN detector.
- Comparing custom detection with YOLO.
- Improving detection accuracy in crowded environments.
- Multi-object tracking.
- Reliable entry and exit counting.
- Occupancy estimation.
- Reducing false counts caused by glass reflections and people visible through windows.

## Future Improvements

- Improve detection accuracy in crowded environments.
- Expand the annotated dataset.
- Improve tracking consistency.
- Develop more reliable entry and exit validation.
- Handle occlusion and duplicate counting.
- Optimize inference performance.
- Build a real-time monitoring dashboard.
- Support multiple camera feeds.

## Author

**Prarabdha Wagle**

- GitHub: [@Prarabdhaw](https://github.com/Prarabdhaw)
- Website: [prarabdhaw.com.np](https://prarabdhaw.com.np)

---

*PeopleFlow — Exploring intelligent pedestrian monitoring through computer vision and deep learning.*
