# -*- coding: utf-8 -*-
"""

@author:
jesus.rogelio_garcia.aguirre@kcl.ac.uk

Utility functions for the main analysis 
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import pandas as pd

##*********************************************************
##************Dumi functions*******************************
##*********************************************************
def norm(v):
    return (v-v.min())/(v.max()-v.min()+1e-10)

def standardisation(v):
    return (v-v.mean())/(v.std()+1e-10)

##*********************************************************
##************Fuzzy clustering metrics*********************
##*********************************************************

def partition_entropy(u):

    u[u==0] = 1 ## to avoid ln(0)... the method intends this value to be zero when multiplied by the membership score of 0

    return -(1/u.shape[-1])*(u * np.log(u)).sum().sum()

def xie_beni_idx(data, cntr, u, m):
    """
    Reference for the method:
    doi: 10.1109/34.85677

    However, the exact implementation I'm using follows the equation in:
    https://doi.org/10.1186/s12911-023-02216-1
    while replacing the **2 for **m as in the original paper.

    This function computes the Xie-Beni index (XB), as per the following
    equation:
        XB =  ̲ ̲Σ̲^̲{̲N̲}̲_̲{̲i̲=̲0̲}̲ ̲Σ̲^̲{̲c̲}̲_̲{̲j̲=̲0̲}̲ ̲(̲U̲i̲j̲)̲^̲m̲ ̲*̲ ̲(̲|̲|̲x̲_̲i̲ ̲-̲ ̲v̲_̲j̲|̲|̲^̲2̲)̲ 
                          N min_{j!=k}(||v_j - v_k\\^2)
    Parameters
    ----------
    data : numpy.ndarray
        Data used for the c means fuzzy clustering.
    cntr : numpy.ndarray
        centroids or "prototypes", output from the c means method.
    u : numpy.ndarray
        Membership scores for the genes.
    m : float
        Fuzzyfication parameter.

    Returns
    -------
    xb : numpy.float
        Xie-Beni index, ranges from 0 to +infinity. 
        "Smaller values of the Xie-Beni index indicate a better fuzzy clustering model fit."
            https://doi.org/10.1186/s12911-023-02216-1

    """
    dumi_sum = 0
    for c in range(len(cntr)):
        dumi_2d = np.tile(cntr[c][:,None], (1,data.shape[-1]))
        dumi_dist = np.sqrt(((data - dumi_2d)**2).sum(axis=0))
        dumi_sum += (u[c]**m)*dumi_dist

    ## calculate the distance between the centroids and
    ## pick the minimum distance, ignoring the diagonal (0)
    euc = pairwise_euclidean_distance(pd.DataFrame(cntr)).values.copy()
    np.fill_diagonal(euc, np.inf)
    min_dist = euc.min().min()

    xb = dumi_sum.sum().sum()/(min_dist*data.shape[-1])

    return xb

##*********************************************************
##***********Visualisation functions***********************
##*********************************************************

def plot_by_fuzzy_cluster(t_points, data, c, membership_treshold, u, cntr,
                          title="Longitudinal gene trajectories by fuzzy membership",
                          y_label = "Gene prevalence",
                          plot_centroids = False,
                          save=None):
    
    """

    Parameters
    ----------
    t_points : list
        List with the tags for the time points.
    data : numpy.ndarray
        Data to plot, values for the genes accross the time points.
    c : int
        Number of centers to consider for the fuzzy clustering.
    membership_treshold : float
        Minimum membership value to consider a gene part of a fuzzy cluster.
    u : numpy.ndarray
        Membership scores for the genes.
    cntr : numpy.ndarray
        Values for the centroids per time point.
    title : str, optional
        String to use as title. 
        The default is "Longitudinal gene trajectories by fuzzy membership".
    y_label : str, optional
        String to use as y_label. 
        The default is "Gene prevalence".
    plot_centroids : bool, optional
        Whether to plot the centroids for each fuzzy cluster. 
        The default is False.
    save : str, optional
        Directory to save the figures. 
        The default is None. If None, the figures are not saved.

    Returns
    -------
    None. Displays the plots for the fuzzy clusters and save the figures if an
    <save> directory is provided.

    """
    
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


##*********************************************************
##*****************Utility functions***********************
##*********************************************************

## euclidean distance matrix
def pairwise_euclidean_distance(data, filler=-100000,
                              norm=False, standardise=False):
    """

    Parameters
    ----------
    data : pandas.DataFrame
        pd.Dataframe with the data to calculate the euclidean distance from.
        The rows must be the samples, and columns the features.
    filler : int, optional
        An arbitrary value to fill the matrix for the missing values. 
        The default is 100000.
    norm : bool, optional
        Whether the input data should be normalised (min-max scaled) per feature. 
        The default is False.
    standardise : bool, optional
        Whether the input data should be standardise (z-scaled) per feature. 
        The default is False.

    Returns
    -------
    euc_dist : pandas.DataFrame
        pd.DataFrame with the euclidean distance per pairs of samples.

    """
        
    print("Computing euclidean distance. This takes a minute...\n")

    gene_names = data.index
    
    euc_dist = pd.DataFrame(filler*np.ones((len(gene_names),len(gene_names))),index=gene_names,columns=gene_names)
    ## prevalence_by_time_norm
    
    if norm and not standardise:
        dumi_norm = np.apply_along_axis(norm, 0, data)
        data = pd.DataFrame(dumi_norm,index=gene_names,columns=data.columns)
        del dumi_norm
    if standardise and not norm:
        dumi_std = np.apply_along_axis(standardisation, 0, data)
        data = pd.DataFrame(dumi_std,index=gene_names,columns=data.columns)
        del dumi_std
    assert not (standardise == True  and norm == True), "Choose only one between norm and standardise..."
    for g1 in gene_names:
        for g2 in gene_names:
            if euc_dist.loc[g2,g1] == filler:
                if g2==g1:
                    euc_dist.loc[g1,g2] = 0
                else:
                    euc_dist.loc[g1,g2] = np.sqrt(((data.loc[g1]-data.loc[g2])**2).sum())
                    euc_dist.loc[g2,g1] = euc_dist.loc[g1,g2]
    
    return euc_dist