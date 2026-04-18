py312_20260414.yml: Backup before installing torch 

To export a Conda environment to yaml:
conda env export > py312.yml

Note: there's an old version of Conda running on Lorenz. To restore a conda environment:
1. Remove it: conda remove -n [ENV NAME] --all
2. Rebuild it: conda env create --file [FILE NAME].yml
