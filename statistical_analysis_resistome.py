# -*- coding: utf-8 -*-
"""

@author:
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
    
The script is a work in progress...
"""

import pandas as pd
import os
import numpy as np
import skfuzzy as fuzz

def norm(v):
    return (v-v.min())/(v.max()-v.min()+1e-10)

def standardisation(v):
    return (v-v.mean())/v.std()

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
missing_samples = []
for idx in new_idx:
    if idx in metadata.index:
        counter += 1
    else:
        missing_samples.append(idx)
print(f"{(100*counter/len(new_idx)):,.2f} % of samples in the ARGs table were found in the metadata...\n")

ARGs_presence.index = new_idx

if len(new_idx) != counter:
    print(f"{len(new_idx) - counter} samples were missing:\n{missing_samples}\n")

    [new_idx.remove(idx) for idx in missing_samples]

instances = new_idx
del new_idx

## looking for the prevalence of ARGs accross the time points

t_points = sorted([t for t in metadata["Timepoint"].unique()])
ARGs = ARGs_presence.columns
ocurrances = pd.DataFrame(np.zeros((len(ARGs_presence.columns),len(t_points))),
                          index = ARGs, columns=t_points)

for ins in instances:

    dumi = ARGs_presence.loc[ins]
    queries = ARGs[dumi==1]
    t_dumi = metadata.loc[ins]["Timepoint"]

    ocurrances.loc[queries,t_dumi] += 1

## check that the ocurrances matrix is correct:
for g in ARGs:
    assert ARGs_presence.loc[instances,g].sum()==ocurrances.loc[g].sum(), f"{g} count is not consistence in the ocurrances matrix and the raw data."


prevalence_by_time = ocurrances.copy()
prevalence_by_gene = ocurrances.copy()
for t in t_points:
    prevalence_by_time[t] = prevalence_by_time[t] / prevalence_by_time[t].values.sum()
for g in ARGs:
    prevalence_by_gene.loc[g] = prevalence_by_gene.loc[g] / prevalence_by_gene.loc[g].values.sum()

## euclidean distance matrix
print("Computing euclidean distance. This takes a minute...\n")
dumi=1000
euc_dist_by_time = pd.DataFrame(dumi*np.ones((len(ARGs),len(ARGs))),index=ARGs,columns=ARGs)
## prevalence_by_time_norm
dumi_norm = np.apply_along_axis(norm, 0, prevalence_by_time)
prevalence_by_time_norm = pd.DataFrame(dumi_norm,index=ARGs,columns=t_points)
del dumi_norm
for g1 in ARGs:
    for g2 in ARGs:
        if euc_dist_by_time.loc[g2,g1] == dumi:
            euc_dist=0
            for t in t_points:
                euc_dist += (prevalence_by_time_norm.loc[g1,t]-prevalence_by_time_norm.loc[g2,t])**2

            euc_dist_by_time.loc[g1,g2] = euc_dist
            euc_dist_by_time.loc[g2,g1] = euc_dist

## clustering using fuzzy c-means
## standardise accross time points (so, per gene)
dumi_std = np.apply_along_axis(standardisation, 0, prevalence_by_time)
prevalence_by_time_std = pd.DataFrame(dumi_std,index=ARGs,columns=t_points)
del dumi_std

# skfuzzy expects (features, samples), so (timepoints, genes)
dumi_fuzzy = prevalence_by_time_std.values.T
centers = range(2,round(len(ARGs)/3))
fpcs = []
for c in centers:

    cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
            data = dumi_fuzzy, 
            c=c, 
            m = 1.75, # Often set slightly lower (1.5–2.0) for high-dimensional gene data
            error=1e-5, 
            maxiter=1000, 
            seed=11)
    fpcs.append(fpc)

## Plot assigned clusters, for each data point in training set
# cluster_membership = np.argmax(u, axis=0)

# prevalence_by_time_std












