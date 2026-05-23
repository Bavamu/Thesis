#from functions import load_obs_dataset, load_prep_traj_dataset
import sys

#sys.path.append('/../../Thesis/')

#from functions import load_obs_dataset, load_prep_traj_dataset   
#from Classification.functions_ml import splitter

from pathlib import Path

# Determine project root (one level above the `Thesis` package dir)
# file: .../Thesis/Classification/Boosting/test.py
# parents[0]=Boosting, [1]=Classification, [2]=Thesis, [3]=<project_root>
project_root = Path(__file__).absolute().parents[2]
sys.path.insert(0, str(project_root))

from functions import load_obs_dataset, load_prep_traj_dataset   
from Classification.functions_ml import splitter


xarr = load_prep_traj_dataset(regrid=True, date='2020-01-01')
#print(sys.executable)

