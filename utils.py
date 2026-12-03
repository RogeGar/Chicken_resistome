# -*- coding: utf-8 -*-
"""

@author:
jesus.rogelio_garcia.aguirre@kcl.ac.uk

Utility functions for the repo
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import pandas as pd
import matplotlib.patches as mpatches
import seaborn as sns
import os

##__________________________
## only used for testing, comment/uncomment accordingly
import skfuzzy as fuzz
from sklearn.datasets import make_blobs
##__________________________

##*********************************************************
##************Dumi functions*******************************
##*********************************************************
def norm(v):
    return (v-v.min())/(v.max()-v.min()+1e-10)

def standardisation(v):
    return (v-v.mean())/(v.std()+1e-10)


def occurrences_per_condition(metadata, ARGs_presence, instances,
                       condition_type, conditions, ARGs):


    idx_per_condition = {}
    for c in conditions:
        dumi = list([idx for idx in metadata[metadata[condition_type]==c].index if idx in ARGs_presence.index])
        idx_per_condition.update({c : dumi})

    ocurrances = pd.DataFrame(np.zeros((len(ARGs_presence.columns),len(conditions))),
                            index = ARGs, columns=conditions)

    for ins in instances:

        dumi = ARGs_presence.loc[ins]
        queries = ARGs[dumi==1]
        c_dumi = metadata.loc[ins][condition_type]

        ocurrances.loc[queries,c_dumi] += 1

    ## look for and drop genes with zero ocurrances since these can 
    ## be problematic in the following analyses
    zero_ocurrances_genes = list(ARGs[ocurrances.sum(axis=1)==0])
    ARGs = ARGs.drop(zero_ocurrances_genes)
    ocurrances = ocurrances.drop(labels=zero_ocurrances_genes,axis=0)
    ##check that the genes with zero ocurrances come from the missing samples
    # for g in zero_ocurrances_genes:
    #     instances_dumi = ARGs_presence.index[ARGs_presence[zero_ocurrances_genes[0]]==1]
    #     assert all(i in missing_samples for i in instances_dumi), f"{g} has zero ocurrances and it seems to be an error..."

    ## check that the ocurrances matrix is correct:
    for g in ARGs:
        assert ARGs_presence.loc[instances,g].sum()==ocurrances.loc[g].sum(), f"{g} count is not consistence in the ocurrances matrix and the raw data."

    return ocurrances, zero_ocurrances_genes

##*********************************************************
##************Fuzzy clustering metrics*********************
##*********************************************************

def partition_coefficient(u):
    """
    Note that the function expects the variables to be ordered like :
        [Number_of_features, Number_of_samples]
    As the skfuzzy package...

    This function computes the partition coefficient (PC), as per the following
    equation:
        PC = ̲ ̲Σ̲^̲{̲N̲}̲_̲{̲i̲=̲0̲}̲ ̲Σ̲^̲{̲c̲}̲_̲{̲j̲=̲0̲}̲ ̲(̲U̲i̲j̲)̲^̲2̲ ̲
                            N
        with:
            N : Number of observations
            c : Number of centroids (prototypes)
            U : membership score matrix
            
    Parameters
    ----------
    u : numpy.ndarray
        Membership scores for the genes.

    Returns
    -------
    PC : np.float
        Partition coefficient.
        "(FP) indicates the average relative amount of
        membership sharing done between pairs of fuzzy
        subsets in U"
        "The disadvantages of the partition coefficient, 
        are its monotonic tendency and lack of direct 
        connection to some property of the data themselves"
           DOI: 10.1016/0167-8655(96)00026-8
        Max is better.
    """
    PC = (u**2).sum().sum()/(u.shape[-1])
    return PC

def modified_partition_coefficient(PC, c):
    """
    Note that the function expects the variables to be ordered like :
            [Number_of_features, Number_of_samples]
        As the skfuzzy package...

    This function computes the modified partition coefficient (MPC), as per the following
    equation:
        MPC = 1 - ̲ ̲_c̲__*(1-PC)
                  (c-1) 
        with:
            PC : Pertition coefficient
            c : Number of centroids (prototypes)
            
    Parameters
    ----------
    PC : numpy.ndarray
        Partition coefficient.
    c : int 
        Number of centroids (prototypes)

    Returns
    -------
    MPC : np.float
        Partition coefficient.
        "The PC measure is modified to eliminate dependency on c
        by applying a linear transformation. By noting that the 
        range of the value of the PC measure is [1/c, 1], a 
        transformation <as per the below equation> can be applied 
        to change its range to [0, 1]."
           DOI: 10.1016/0167-8655(96)00026-8
        Max is better.
    """
    
    MPC = 1-(c/(c-1))*(1-PC)

    return MPC

def partition_entropy(u):

    """
    Note that the function expects the variables to be ordered like :
            [Number_of_features, Number_of_samples]
        As the skfuzzy package...

    This function computes the entropy coefficient (EC), as per the following
    equation:
        PE = ̲ ̲Σ̲^̲{̲N̲}̲_̲{̲i̲=̲0̲}̲ ̲Σ̲^̲{̲c̲}̲_̲{̲j̲=̲0̲}̲ (U̲i̲j̲)̲ln̲(̲U̲i̲j̲)̲ ̲
                            N
        with:
            N : Number of observations
            c : Number of centroids (prototypes)
            U : membership score matrix
            
    Parameters
    ----------
    u : numpy.ndarray
        Membership scores for the genes.

    Returns
    -------
    PE : np.float
        Partition entropy.
        "PE is a scalar measure of the amount of fuzziness
        in a given U, the limitation of the classification 
        entropy can be attributed to its apparent monotonicity 
        and to an extent, to the heuristic nature of the rationale 
        underlying its formulation."
            DOI: 10.1016/0167-8655(96)00026-8
        Minimum is better.
    """

    u[u==0] = 1 ## to avoid ln(0)... the method intends this value to be zero when multiplied by the membership score of 0

    PE = -(1/u.shape[-1])*(u * np.log(u)).sum().sum()

    return PE

def xie_beni_idx(data, cntr, u, m):
    """
    Note that the function expects the variables to be ordered like :
            [Number_of_features, Number_of_samples]
        As the skfuzzy package...

    Reference for the method:
    doi: 10.1109/34.85677

    However, the exact implementation I'm using follows the equation in:
    https://doi.org/10.1186/s12911-023-02216-1
    while replacing the **2 for **m as in the original paper.
    ________________________________________________________________________
    This function computes the Xie-Beni index (XB), as per the following
    equation:
        XB =  ̲ ̲Σ̲^̲{̲N̲}̲_̲{̲i̲=̲0̲}̲ ̲Σ̲^̲{̲c̲}̲_̲{̲j̲=̲0̲}̲ ̲(̲U̲i̲j̲)̲^̲m̲ ̲*̲ ̲(̲|̲|̲x̲_̲i̲ ̲-̲ ̲v̲_̲j̲|̲|̲^̲2̲)̲ 
                          N min_{j!=k}(||v_j - v_k\\^2)
        with:
            N : Number of observations
            c : Number of centroids (prototypes)
            U : membership score matrix
            x : data
            v : an arbitrary centroid (prototype)
    _________________________________________________________________________
    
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
    XB : numpy.float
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

    XB = dumi_sum.sum().sum()/(1e-9 + min_dist*data.shape[-1])

    return XB

def fuzzy_silhouette(u, data, alpha=1):

    """
    Note that the function expects the variables to be ordered like :
            [Number_of_features, Number_of_samples]
        As the skfuzzy package...

    This function computes the fuzzy silhouette coefficient (EC).
    Reference for the method, qeuations, and definitions:
        doi:10.1016/j.fss.2006.07.006

    FS =  ̲__Σ̲^̲{̲N̲}̲_̲{̲i̲=̲0̲}̲(̲U̲p̲i̲-̲U̲q̲i̲)̲^̲{̲a̲l̲p̲h̲a̲}̲S̲i̲__
             Σ^{N}_{i=0}(Upi-Uqi)^{alpha}

        i ∈{1, 2,...,N}, p ∈{1,...,c}
        N : Number of observations
        S_i : Silhouette of oservation i.
        U_pi : Largest fuzzy score for observation i.
        U_qi : Second largest fuzzy score for observation i.
        alpha : Weighting coefficient (alpha>0).
                "when  approaches zero from above, the FS measure 
                in in the above equation, approaches the crisp silhouette 
                (CS). In the limit, CS is obtained as a particular case of 
                FS by setting alpha = 0. Conversely, increasing alpha moves 
                FS away from CS by diminishing the relative importance of 
                data objects in overlapping areas. Accordingly, increasing 
                alpha tends to stress the effect of revealing smaller 
                regions with higher data densities (subclusters), if they 
                exist."
                    doi:10.1016/j.fss.2006.07.006

    """
    S = silhouette(u, data)
    numerator = 0
    denominator = 0
    for i in range(u.shape[-1]):
        u_pi = np.sort(u[:,i])[-1]
        u_qi = np.sort(u[:,i])[-2]
        dumi = (u_pi-u_qi)**alpha
        numerator += (dumi*S[i])
        denominator += dumi

    FS = numerator / (denominator + 1e-9)
    return FS

def silhouette(u, data):
    """
    Note that the function expects the variables to be ordered like :
            [Number_of_features, Number_of_samples]
        As the skfuzzy package...

    This function computes the silhouette (S) for all observations i
    in the data x.
    Reference for the method, qeuations, and definitions:
        doi:10.1016/j.fss.2006.07.006

    S_i = ___b̲_̲p̲i̲ ̲-̲ ̲a̲_̲p̲i̲___
           max(b_pi, a_pi)
            
    **  In case p is a singleton, i.e. if it is constituted uniquely 
        by object i, then the silhouette of this object is defined 
        as S_i = 0

    with:

        i ∈{1, 2,...,N}, p ∈{1,...,c}
        N : Number of observations
        c : Number of centroids (prototypes)
        a_pi : average distance (same used in fuzzy c-means) of object i 
               to all other objects belonging to cluster p
        d_qi : average distance of i-th object to all objects belonging to 
               another cluster q, q!=p
        b_pi : the minimum d_qi computed over q = 1,...,c, q != p, which 
               represents the dissimilarity of object i to its closest
               neighboring cluster.  
        U : membership score matrix
        x : data
        v : an arbitrary centroid (prototype)
    
    Parameters
        ----------
        data : numpy.ndarray
            Data used for the c means fuzzy clustering.
        u : numpy.ndarray
            Membership scores for the genes.

        Returns
        -------
        S : numpy.ndarray
            Vector with the silhouettes for all the observations in the data, 
            ranges from -1 to +1.  
            "the higher S_i , the better the assignment of object
            i to cluster p (cluster with the highest fuzzy membership 
            score)"
                doi:10.1016/j.fss.2006.07.006
    """
    S = np.zeros(u.shape[-1])
    hard_cluster = u.argmax(axis=0)
    x = data
    for i in range(u.shape[-1]):
        obs_i = x[:,i]
        cluster_p = hard_cluster[i]
        idx_p = (hard_cluster == cluster_p)
        if sum(idx_p) > 1:
            dumi = np.tile(obs_i[:, None], (1, sum(idx_p)))
            a_pi = sum(np.sqrt(sum((x[:,idx_p] - dumi)**2)))/(sum(idx_p))
            b_pi = np.inf
            for c in range(u.shape[0]):
                if not c == cluster_p:
                    dumi_idx = (hard_cluster == c)
                    if sum(dumi_idx) > 0:
                        dumi = np.tile(obs_i[:, None], (1, sum(dumi_idx))) 
                        d_qi = sum(np.sqrt(sum((x[:,dumi_idx] - dumi)**2)))/(sum(idx_p))
                        if b_pi > d_qi:
                            b_pi = d_qi
            S[i] = (b_pi-a_pi) / max(a_pi,b_pi)
        else:
            S[i]=0 

    return S

def naive_assessment(metrics, max_metrics, min_metrics ,
                     max_clusters = True):
    """
    This method will pick the number of centres using a metrics DataFrame
    with the score under different metrics. The method chooses the number
    of centres that score the best in the most metrics.

    Parameters
    ----------
    metrics : pandas.DataFrame
        metrics : pandas.DataFrame
        Data frame with index as the number of tested centres and columns the
        used metric to assess the fitness of the fuzzy clusterin.
    max_metrics : list
        Metrics in which a higher value indicates a better fitness.
    min_metrics : list
        Metrics in which a lower value indicates a better fitness.
    max_clusters : TYPE, optional
        Whether the maximum number of cluster should be priority in case there
        are more than one number of centres tied in total metrics rank as best.
        The default is True.

    Returns
    -------
    best : int
        "optimal" number of centres.

    """
    ## higher values of PC, MPC, and FS are better
    dumi_max = list(metrics.index[metrics[max_metrics].values.argmax(axis=0)])
    ## lower values of PE and XBI are bettter
    dumi_min = list(metrics.index[metrics[min_metrics].values.argmin(axis=0)])
    best_c_per_metric = dumi_max+dumi_min
    Cs, counts = np.unique(best_c_per_metric, return_counts=True)
    best = None
    b_counts = 0
    for c, count in zip(Cs, counts):
        if max_clusters:
            if count >= b_counts:
                b_counts = count
                best = c
        else:
            if count > b_counts:
                b_counts = count
                best = c

    return best

def smart_assessment(metrics, minimise=["PE","XBI"]):
    """
    This function pick the "optimal" number of centers for a fuzzy 
    c-means clustering using a table with assessment metrics

    Parameters
    ----------
    metrics : pandas.DataFrame
        Data frame with index as the number of tested centres and columns the
        used metric to assess the fitness of the fuzzy clusterin.
    minimise : list, optional
        The algorithm assumes that the metrics should be maximise. So, if metrics
        that should be minimise are used, these need to be stated. These will be
        corrected after min/max scaling them. 
        The default is ["PE","XBI"].

    Returns
    -------
    assorted_compound_metric : pandas.Series
        Series with the "optimal" number of centres in order. The index is
        the number of centres, and the value is the final score that that number
        of centres had. The highest the score the better.

    """
    dumi_norm = np.apply_along_axis(norm, 0, metrics.values)
    metrics_norm = pd.DataFrame(dumi_norm,index=metrics.index,columns=metrics.columns)

    if not minimise is None:
        metrics_norm[minimise] = 1 - metrics_norm[minimise]

    assorted_compound_metric = metrics_norm.sum(axis=1).sort_values(ascending=False)
    return assorted_compound_metric
    

##*********************************************************
##***********Visualisation functions***********************
##*********************************************************

def plot_presence_absence_table(data, colors = ["#f0f0f0", "#114b88"],
                                inches_per_sample = 0.16,
                                inches_per_column = 1.75,
                                title="presence-absence",
                                save = None):
    

    # about 0.16 inches per sample are needed to be able to add the labels
    hight = int(len(data)*inches_per_sample)
    width = int(data.shape[-1] * inches_per_column)
    fig, ax = plt.subplots(figsize=(width, hight))

    sns.heatmap(
        data,
        ax=ax,
        cmap=colors,
        cbar=False,
        linewidths=0.5,
        linecolor="white",
        yticklabels=1  # Force Seaborn to draw every single label
    )



    # style all y-axis labels so they fit cleanly
    ax.tick_params(axis="y", labelsize=7, length=2, pad=2)
    plt.yticks(rotation=0)

    # move x-axis labels to the top so they are visible from the start
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.tick_params(axis="x", labelsize=10)

    # Add a clean legend above the plot
    legend_handles = [
        mpatches.Patch(color=colors[1], label="Present (1)"),
        mpatches.Patch(color=colors[0], label="Absent (0)")
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=2,
        frameon=False
    )

    plt.tight_layout()
    if not save is None:
        plt.savefig(os.path.join(save,title+".png"), dpi=300, bbox_inches="tight")

    plt.show()
    return

def plot_by_fuzzy_cluster(t_points, data, c, membership_treshold, u, cntr,
                          title : str ="Longitudinal gene trajectories by fuzzy membership",
                          y_label : str = "Gene prevalence",
                          x_label : str = "Categories",
                          plot_centroids : bool = False,
                          save: str = None):
    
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
        ax.set_xlabel(x_label)
        ax.grid(True, linestyle=':', alpha=0.5)
        if c_idx == 0:
            ax.set_ylabel(y_label)
            ax.tick_params(axis="y", rotation=90)

    ## add shared colourbar for membership scores
    sm = matplotlib.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), pad=0.02, aspect=25)
    cbar.set_label('Membership Score ($u_{ij}$)', fontsize=11)

    plt.suptitle(title, fontsize=24, y=1.03)
    
    if not save is None:
        plt.savefig(os.path.join(save,title+".png"), dpi=300, bbox_inches="tight")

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
        
    ##print("Computing euclidean distance. This takes a minute...\n")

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


##***********************************************
##***********************************************
##*********For testing (uncomment)***************
##***********************************************
##***********************************************
# if __name__ == "__main__":

#     ##________________________________________________________
#     ##________________________________________________________
#     ##**************Test fuzzy clustering metrics*************
    
#     ## uncomment the "import skfuzzy as fuzz" as the beggining of the script
#     ## for testing with the following functions

#     ## This is a modified version of the library fuzz example:
#     ## https://scikit-fuzzy.readthedocs.io/en/latest/auto_examples/plot_cmeans.html
#     ## I'll test with different number of centers to check
#     ## that the metrics correctly lead to the optimal c...

#     ## set seed for reproducibility
#     seed = 11
#     np.random.seed(seed)  
#     ## define cluster centers
#     D = 5 ##dimensions
#     C = 7 ##number of centres
#     centres = np.random.rand(C,D)

#     ## define cluster sigmas
#     sigmas = np.random.rand(C,D)

#     ## Generate test data
#     samples = 500## number of samples
#     pts, labels = make_blobs(n_samples=samples, n_features=D, 
#                              centers=C, 
#                              cluster_std=10*np.random.rand(), 
#                              random_state=seed)       
#     pts = pts.T
#     Cs_test = int(np.sqrt(samples))
#     fpcs = np.zeros(Cs_test) # partition coefficient
#     mpcs = np.zeros(Cs_test) # modified partition coefficient
#     pes = np.zeros(Cs_test) # partition entropy
#     xbis = np.zeros(Cs_test) # xie-beni index
#     fss = np.zeros(Cs_test) # fuzzy silhouette
#     m = 1.8
#     counter_dumi = 0
#     metrics = pd.DataFrame([],index = list(range(2,Cs_test)), 
#                                columns = ["MPC","PE","XBI","FS"])
#     for c in range(2,Cs_test):
    
#             cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
#                     data = pts, 
#                     c=c, 
#                     m = m,
#                     error=1e-5, 
#                     maxiter=1000, 
#                     seed=seed)
#             pc = partition_coefficient(u)
#             # metrics.loc[c,"PC"] = partition_coefficient(u)
#             assert (np.abs(fpc-pc)<1e-5), "The implemented partition coefficient and the package FPC differ..."
#             metrics.loc[c,"MPC"] = modified_partition_coefficient(pc, c)
#             metrics.loc[c,"PE"] = partition_entropy(u)
#             metrics.loc[c,"XBI"] = xie_beni_idx(pts, cntr, u, m)
#             metrics.loc[c,"FS"] = fuzzy_silhouette(u, pts, alpha=1)
#             counter_dumi += 1

#     naive = naive_assessment(metrics, max_metrics=["MPC","FS"], min_metrics=["PE","XBI"])
#     smart = smart_assessment(metrics, minimise=["PE","XBI"])

#     print(f"The real number of centres is: {C}")
#     print(f"The naive selection method chose: {int(naive)}")
#     print(f"The first pick with the smart method is: {int(smart.index[0])}")
    
    ##________________________________________________________
    ##________________________________________________________