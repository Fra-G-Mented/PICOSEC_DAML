This code aims to achieve optimal timing performance from a PICOSEC Micromegas detector using machine learning techniques.
It uses detector signal waveforms acquired with an oscilloscope ad pre-analyzed in MATLAB with the conventional procedure used in the PICOSEC Collaboration.
The aim is to train a neural network capable of enhancing the timing properties extracted with a Constant Fraction Discrimination (CFD) algorithm, learning the residual correction needed to correct from the avalanche-induced time walk effect.
With main.py, the dataset is loaded, processed and then a model (either a 1D CNN or a MLP) is trained and evaluated. The main parameters can be tuned in the config.py file. 
