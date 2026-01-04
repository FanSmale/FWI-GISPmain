# Fidelity-Enhanced Neural Network for Geometric-Invariant and Structure-Preserving Seismic Inversion

## Folder： (root directory)
### param_config.py
The global important variables of program operation are recorded, including some unique variables to each dataset.
### path_config.py
The path where the program runs. Among them, please modify the variable "main_dir" to your storage location.
### test.py (main running program)
The main program for testing the model.
### train.py
The main program for training FWI-GISP. 
## Folder：Net
### FWI-GISP.py
Network architecture of FWI-GISP for OpenFWI and Marmousi datasets.
### FWI-GISPseg.py
Network architecture of FWI-GISP+ for SEGSimulation and SEGSalt datasets.
## Folder：func
### data.py
Several methods for loading seismic data and velocity models are documented.
### data_reader.py
Several methods in test for reading seismic data and velocity models in batches and individually are documented.
### utils.py
Evaluation metrics and some common operations are documented.
