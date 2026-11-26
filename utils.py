# -*- coding: utf-8 -*-
"""

@author:
jesus.rogelio_garcia.aguirre@kcl.ac.uk

Utility functions for the main analysis 
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib

##*********************************************************
##************Dumi functions*******************************
##*********************************************************
def norm(v):
    return (v-v.min())/(v.max()-v.min()+1e-10)

def standardisation(v):
    return (v-v.mean())/(v.std()+1e-10)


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