# BatteryModelUncertaintyQuantification
Bayesian Uncertainty Quantification of battery model parameterisations.


## Usage:
I am creating this as an editable package to keep a neat file structure.
Therfore, to use this repo, you need to create the conda env directly from the environment.yml file in this repo, using the following code:

```bash 
conda env create -f environment.yml
conda activate WillsDissEnv
```
To check it has worked:
```bash
pip show BatteryModelUncerQuant
```

If the environment.yml file is changed to account for additional / the removal of Python libraries,
```bash 
conda env update -f environment.yml --prune
```