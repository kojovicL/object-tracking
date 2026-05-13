# Video Object Counting

A computer vision project for detecting and counting blue bone objects in video footage using OpenCV. The system processes multiple videos, tracks objects across frames, applies filtering criteria to distinguish valid objects from noise, and evaluates accuracy against ground truth data. The algorithm is optimized for detecting objects in these specific videos.

## Features

- **Object Detection**: Uses HSV color masking to identify blue objects in video frames
- **Contour Analysis**: Filters objects based on area, circularity, and shape characteristics
- **Object Tracking**: Assigns unique IDs to objects and tracks them across frames
- **Maturity Filtering**: Requires objects to be visible for a minimum number of frames to be counted
- **Region of Interest (ROI)**: Defines a pickup area for counting collected objects
- **Real-time Visualization**: Displays tracked objects with IDs and frame counts
- **Accuracy Evaluation**: Compares detected counts with ground truth using Mean Absolute Error (MAE)

## Requirements

- Python 3.x
- OpenCV (`opencv-python`)
- Pandas
- Scikit-learn
- NumPy

## Installation

1. Clone or download the project repository
2. Install dependencies:
   ```bash
   pip install opencv-python pandas scikit-learn numpy
   ```

## Data Structure

The project expects the following data structure:

```
data/
├── video1.mp4 through video10.mp4  # Input video files
└── count.csv                       # Ground truth counts
```

The `count.csv` file should contain columns:
- `video`: Video filename (e.g., "video1")
- `count`: Expected number of bones in that video

## Usage

1. Place your video files in the `data/` directory as `video1.mp4`, `video2.mp4`, etc.
2. Update `data/count.csv` with the ground truth counts for each video
3. Run the tracking script:
   ```bash
   python tracking.py
   ```

The script will:
- Process each video sequentially
- Display real-time tracking visualization
- Count bones that enter the ROI and meet maturity criteria
- Output the Mean Absolute Error comparing detected vs. expected counts

## Configuration

Key parameters can be adjusted at the top of `tracking.py`:

- `ROI_TOP_LEFT` / `ROI_BOTTOM_RIGHT`: Define the pickup region coordinates
- `BLUE_BONE_LOW` / `BLUE_BONE_HIGH`: HSV color range for blue detection
- `MIN_AREA` / `MAX_AREA`: Size filtering thresholds
- `GRACE_PERIOD_FRAMES`: Frames to wait before confirming object disappearance
- `MIN_FRAMES_TO_QUALIFY`: Minimum frames an object must be seen to count as valid

## Output

The script outputs:
- Real-time console messages for each confirmed bone collection
- Final Mean Absolute Error between detected and ground truth counts
- Visual feedback showing tracked objects and current count

## Algorithm Overview

1. **Preprocessing**: Convert frames to HSV, apply color masking, morphological operations
2. **Detection**: Find contours, filter by size and circularity
3. **Tracking**: Match centers across frames, assign IDs, track visibility
4. **Validation**: Apply maturity filter and ROI check for counting
5. **Evaluation**: Compare results with ground truth data

## Contributing

Feel free to modify parameters, add features, or improve the tracking algorithm. Ensure videos are in MP4 format and follow the naming convention.