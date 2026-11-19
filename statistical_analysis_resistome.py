# -*- coding: utf-8 -*-
"""

@author: k2585479
jesus.rogelio_garcia.aguirre@kcl.ac.uk

V0.1

This is intended to be the main script to perform the following task:
    Determine whether the chicken gut resistome is organised into groups of 
    resistance genes and/or mobile resistant genes that change together over 
    the production cycle (resistance modules), rather than as individual genes 
    as analysed in the published studies. Model how these modules change 
    within each farm from t1 to t3, and test whether the temperature and 
    humidity conditions in the period before each sampling, and antibiotic 
    use, explain these changes. Then determine whether the same modules are 
    found in the genomes of E. coli isolates from the same farms and time 
    points, including on mobile genetic elements, and whether carrying them 
    explains the isolates’ resistance phenotypes after accounting for the 
    population structure of the isolates.
    

"""

import pandas as pd
import os
import numpy as np
import sklearn

## set directories and file names
repo_dir = os.getcwd()
ARGs_presence_file = "MGS_ARGs_NatFood2023.xlsx"
sup_tabs_FoodPaper_file = "Supplementary_tables_FoodPaper.xlsx"

## load data and clean files
metadata = pd.read_excel(os.path.join(repo_dir,sup_tabs_FoodPaper_file), 
                         index_col=0, sheet_name = "samples_metadata")

ARGs_presence = pd.read_excel(os.path.join(repo_dir,ARGs_presence_file),
                              index_col=0, sheet_name="ARGBinary")
ARGs_presence = ARGs_presence.drop(labels="(blank)",axis=0)
ARGs_presence = ARGs_presence.drop(labels="(blank)",axis=1)
new_idx = [idx[:-3] for idx in ARGs_presence.index]

## check that the samples are in the metadata file too
counter = 0
missing_ARGs = []
for idx in new_idx:
    if idx in metadata.index:
        counter += 1
    else:
        missing_ARGs.append(idx)
print(f"{(100*counter/len(new_idx)):,.2f} % of samples in the ARGs table were found in the metadata...\n")

if len(new_idx) != counter:
    print(f"{len(new_idx) - counter} samples were missing:\n{missing_ARGs}\n")

## looking for the prevalence of ARGs accross the time points

t_points = sorted([t for t in metadata["Timepoint"].unique()])













