# SciML-Project-1-ROBER-PINN
Evaluation of PINN model of ROBER chemical kinetics using a Pseudo-Steady-State-Approximation (PSSA) on reactive intermediates

I worked on this project in VSCode. As such, the order in which to run the files is not clear UNLESS YOU READ THIS DOCUMENT.

1) install the appropriate Python packages using pip commands in your local environment. We only need the CPU feature for training
2) Run the extract_analytical_and_noisy_data.py file to generate training data using BDF solver, change filepaths to be local to your machine
3) Run Train_NN.py to see trained model without data loss functions and run Train_NN_With_Data.py to see trained model results with data loss considered
