# UA-CGMC-EUD

## Description
This project is a deep learning-based microseismic signal processing system. It focuses on Microseismic Signal Identification (Single/Multi-channel Identification) and Microseismic Wave Arrival Time Picking. 

## Environment Requirements
To run this project, you need the following environment and dependencies:
- Python 3.7 or higher
- PyTorch 1.7.0 or higher
- CUDA (optional, for GPU acceleration)
- NumPy
- Pandas
- Scikit-learn
- Openpyxl (for Excel/CSV logging)

## Installation and Setup
1. Clone this repository to your local machine.
2. Ensure you have the required Python environment. It is recommended to use a virtual environment or Conda.
3. Install the necessary dependencies:
   pip install torch numpy pandas scikit-learn openpyxl
4. Verify that the project structure is intact:
   UA-CGMC-EUD/
   ├── Single channel/
   ├── Multi-channel/
   └── Arrival Time Picking/

## Usage Instructions
The project is divided into three main modules. You can train and run models within their respective directories.

### Data Preparation
The training scripts typically read datasets in CSV format. You need to prepare data.csv containing waveform data and label.csv with corresponding labels or arrival positions within the relevant module directory.

### Training a Model
To train a model, navigate to the specific module directory and run the training script. For example, to train the 2000-sample arrival picking model:
1. Open a terminal or command prompt.
2. Navigate to the directory:
   cd "Arrival Time Picking/2000Arrival Picking"
3. Run the training script:
   python train.py

The training process will automatically save the best model weights as .pkl files and record training logs.

## Testing and Examples
Each module includes a testing script to evaluate model performance on a test set.

### Running a Test Example
To evaluate the 2000-sample arrival picking model:
1. Navigate to the directory:
   cd "Arrival Time Picking/2000Arrival Picking"
2. Run the testing script:
   python testing2.py

The script will output performance metrics such as Accuracy, Precision, Recall, and F1-score.

## Notes
Only partial data is provided in this project; please contact the author for the complete dataset. This project is suitable for scenarios such as microseismic monitoring and microseismic early warning. 