# Probabilistic Graphical Models to Probabilistic Programs
Master's Research Project by Paul Kurdo

## Getting Started

### 1. Environment Setup
Ensure you are in the project's root directory:
```bash
cd Probabilistic-Graphical-Models-to-Probabilistic-Programs-main
```

### 2. Install Dependencies
Install the required Python packages:
```bash
pip install -r requirements.txt
```

**[Optional] GPU Acceleration:**
If you have a CUDA-compatible NVIDIA GPU and wish to enable hardware acceleration for the YOLO models:
```bash
pip install -r requirements-cuda.txt
```

### 3. Launch the Dashboard
Run the main application:
```bash
python main.py
```
Once initialised, open your web browser and navigate to:
**[http://127.0.0.1:8050](http://127.0.0.1:8050)**

*Note: The initial load may take a few moments for loading Dash presets*

---

## Project Structure

### Computer Vision Models
The dashboard utilises two YOLO models found in the following directories:
*   `notebook-node/`: Contains the **non-OBB model** used for detecting latent variables, observed variables, arrowheads, plates, and hyperparameters. Includes training weights, images, and performance metrics.
*   `notebook-arrow/`: Contains the **OBB (Oriented Bounding Box) model** dedicated to detecting directed arrow bodies. Includes training weights and metrics.
*   `notebook/`: **(Not used in the final application)** Contains the initial baseline model referred to in the research report. 

### Data & Outputs
*   `images-detect/`: Output directory for the "Scan Image" feature. Stores detection outputs and corresponding `.json` graph data. Includes the runs analysed in the research report.
*   `images-unseen/`: Raw test images used for the evaluation section of the report.
*   `saved-graphs/`: A collection of some preset PGM graphs used for testing and demonstration.
*   `uploaded-datasets/`: Storage for any user provided datasets uploaded via the dashboard.

---

## Notes
*   **IMPORTANT:** This application allows for the execution of generated Python code in a local environment within the Dash Ace editor. It is intended for local research use only.
