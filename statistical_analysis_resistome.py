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
import matplotlib.pyplot as plt
import matplotlib
from scipy.stats import chi2_contingency, MonteCarloMethod

##*********************************************************
##**************Functions**********************************
##*********************************************************
def norm(v):
    return (v-v.min())/(v.max()-v.min()+1e-10)

def standardisation(v):
    return (v-v.mean())/v.std()

def plot_by_fuzzy_cluster(data, c, membership_treshold, u, cntr,
                          title="Longitudinal gene trajectories by fuzzy membership",
                          y_label = "Gene prevalence",
                          plot_centroids = False,
                          save=None):
    
    
    
    plt.rc('font', size=18)          # Default text size
    plt.rc('axes', titlesize=22)     # Axes title
    plt.rc('axes', labelsize=20)     # X and Y axis labels
    plt.rc('xtick', labelsize=16)    # X tick labels
    plt.rc('ytick', labelsize=16)    # Y tick labels
    plt.rc('legend', fontsize=18)    # Legend text
    plt.rc('figure', titlesize=24)   # Figure suptitle

        
    ## plot assigned clusters, for each data coloured by their membership value

    fig, axes = plt.subplots(1, c, figsize=(20, 7), sharey=True)

    cmap = matplotlib.cm.plasma
    norm = matplotlib.colors.Normalize(vmin=membership_treshold, vmax=1.0)
    cluster_membership = u.argmax(axis=0)
    max_memb_val = u.max(axis=0)

    for c_idx in range(c):
        ax = axes[c_idx]
        
        ## select genes belonging to this cluster above a minimum threshold
        gene_idxs = np.where((cluster_membership == c_idx) & (max_memb_val >= membership_treshold))[0]
        dumi_memberships = u[c_idx, gene_idxs]
        
        ## sort ascending so high-membership core genes plot on top
        ## -saw this recommendation online-
        sorted_idxs = np.argsort(dumi_memberships)

        ## plot genes prevalecens 
        for idx in sorted_idxs:
            g = gene_idxs[idx]
            membership = dumi_memberships[idx]
            ax.plot(
                t_points,
                data[g],
                color=cmap(norm(membership)),
                alpha=0.75,
                linewidth=1.5
            )
        
        ## display the cluster centroid
        if plot_centroids:
            ax.plot(
                t_points,
                cntr[c_idx],
                color='black',
                linestyle='--',
                linewidth=2.5,
                label='Cluster Centroid'
            )
        
        ax.set_title(f'Cluster {c_idx + 1} (n={len(sorted_idxs)})')
        ax.set_xlabel('Time point')
        ax.grid(True, linestyle=':', alpha=0.5)
        if c_idx == 0:
            ax.set_ylabel(y_label)

    ## add shared colourbar for membership scores
    sm = matplotlib.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), pad=0.02, aspect=25)
    cbar.set_label('Membership Score ($u_{ij}$)', fontsize=11)

    plt.suptitle(title, fontsize=24, y=1.03)
    if not save is None:
        plt.savefig(save+title+".png", dpi=300, bbox_inches="tight")

    plt.show()
    return


##********************************************************
##*******************Directories**************************
##********************************************************
## set directories and file names
repo_dir = os.getcwd()
ARGs_presence_file = "MGS_ARGs_NatFood2023.xlsx"
sup_tabs_FoodPaper_file = "Supplementary_tables_FoodPaper.xlsx"
outputs_dir = os.path.join(repo_dir,"outputs/")

#*********************************************************
##**********************Seeds*****************************
##********************************************************
random_seed = 11
random_generator_np = np.random.default_rng(seed=random_seed)


#*********************************************************
##******************Main analysis*************************
##********************************************************
if __name__ == "__main__":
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

    ## look for and drop genes with zero ocurrances since these can 
    ## be problematic in the following analyses
    zero_ocurrances_genes = list(ARGs[ocurrances.sum(axis=1)==0])
    ARGs = ARGs.drop(zero_ocurrances_genes)
    ocurrances = ocurrances.drop(labels=zero_ocurrances_genes,axis=0)
    ##check that the genes with zero ocurrances come from the missing samples
    for g in zero_ocurrances_genes:
        instances_dumi = ARGs_presence.index[ARGs_presence[zero_ocurrances_genes[0]]==1]
        assert all(i in missing_samples for i in instances_dumi), f"{g} has zero ocurrances and it seems to be an error..."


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


    ##******************************************
    ## clustering using fuzzy c-means
    ## for info about the method, refer to the 
    ## original paper (DOI: 10.1109/FUZZ.2002.1005026)
    ## *****************************************
    ## standardise accross time points (so, per gene)
    dumi_std = np.apply_along_axis(standardisation, 0, prevalence_by_time)
    prevalence_by_time_std = pd.DataFrame(dumi_std,index=ARGs,columns=t_points)
    del dumi_std

    # skfuzzy expects (features, samples), so (timepoints, genes)
    dumi_fuzzy = prevalence_by_time_std.values.T
    ## try different number of centers and pick the best
    ## using the max fuzzy partition coefficient (FPC)
    ## as described in the documentation of the
    ## implemented package: https://scikit-fuzzy.readthedocs.io/en/latest/auto_examples/plot_cmeans.html
    ## information on the selection of HPs: https://doi.org/10.48550/arXiv.1004.1307
    max_centers = int(np.sqrt(len(ARGs)))
    centers = range(2,max_centers)
    fpcs = np.zeros(len(range(2,max_centers)))
    print("Computing fuzzy c-means with varying number of clusters...\n")
    counter_dumi=0
    N,D = len(ARGs),len(t_points)
    ## The commented out equation is suggested in the HPs reference, 
    ## for the fuzziﬁcation parameter "m", but it probably won't be 
    ## useful for such a low dimensionallity (|t_points| = 3)
    ## I tested it and it is not convincing. I chose another
    ## value based on literature and experimentation
    m = 1.8 #1 + ((148/N)+22.05)/(np.sqrt(D)) + ((12.33/N)+0.243)*D**(-0.0406*np.emath.log(N)-0.1134)
    for c in centers:

        cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
                data = dumi_fuzzy, 
                c=c, 
                m = m,
                error=1e-5, 
                maxiter=1000, 
                seed=random_seed)
        fpcs[counter_dumi] = fpc
        counter_dumi += 1

    ## show results for the fpcs:
    plt.plot(centers,fpcs,marker='x')
    plt.xlabel('Number of centers')
    plt.ylabel('Fuzzy partition coefficient')
    plt.title("Fuzzy partition coefficient for different number of centroids")
    plt.grid(True)
    plt.show()

    ## cluster with fuzzy c-means using the
    ## c with the max FPC
    c = list(centers)[fpcs.argmax()]
    print(f"Computing clusters with best c, c={c}")
    cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
                data = dumi_fuzzy, 
                c=c, 
                m = m, # Often set slightly lower (1.5–2.0) for high-dimensional gene data
                error=1e-5, 
                maxiter=1000, 
                seed=random_seed)

    ## treshold for the membership value to count a gene as
    ## part of that cluster
    membership_treshold = 0.75

    ## plot the trajectories using the standardised data
    title = "Longitudinal gene trajectories by fuzzy membership (standardised data)"
    y_label = "Standardised prevalence"
    plot_by_fuzzy_cluster(prevalence_by_time_std.values, c, membership_treshold, 
                        u, cntr, title=title, y_label=y_label,
                        plot_centroids=True,
                        save=outputs_dir)

    ## plot the trajectories using the normalised data
    title = "Longitudinal gene trajectories by fuzzy membership (normalised data)"
    y_label = "Normalised prevalence"
    plot_by_fuzzy_cluster(prevalence_by_time_norm.values, c, membership_treshold, 
                        u, cntr, title=title, y_label=y_label,
                        save=outputs_dir)



    ##*************************************************
    ## testing for significance in longitudinal changes
    ## ************************************************
    print("Running statistical (chi-squared) analyses.\n This step takes a few minutes.")
    change_statistic_and_P = pd.DataFrame([],columns=["statistic","P-value"],index=ARGs)
    for g in ARGs:
        ## contingency table for the gene
        dumi = np.zeros((2,len(t_points))) # first row gene present, second absent
        dumi[0,:] = ocurrances.loc[g].values
        dumi[1,:] = len(instances) - ocurrances.loc[g].values
        res = chi2_contingency(dumi, 
                            correction=False,
                            method=MonteCarloMethod(n_resamples=int(10e5), 
                                                    rng=random_generator_np))
        change_statistic_and_P.loc[g,"statistic"] = res.statistic 
        change_statistic_and_P.loc[g,"P-value"] = res.pvalue

    dumi_results = pd.DataFrame([], index=ARGs,
                                columns=["hard_fuzzy_cluster","membership_score","chi-sqrt_P-v"])
    hard_fuzzy_clusters = u.argmax(axis=0)
    membership_scores = u.max(axis=0)

    dumi_results["hard_fuzzy_cluster"] = hard_fuzzy_clusters
    dumi_results["membership_score"] = membership_scores
    dumi_results["chi-sqrt_P-v"] = change_statistic_and_P["P-value"]
    dumi_results.to_csv(os.path.join(outputs_dir,"preliminary_results.csv"))










