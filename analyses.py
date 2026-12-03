# -*- coding: utf-8 -*-
"""

@author:
jesus.rogelio_garcia.aguirre@kcl.ac.uk

Functions automating the analyses that will be repeated for 
different conditions. E.g., per farm level... 
"""

import numpy as np
import pandas as pd
import utils
import skfuzzy as fuzz
import seaborn as sns
import os
import matplotlib.pyplot as plt


def genes_conditioned_category_presence(data_master, 
                                   category_type : str, 
                                   ARGs : list,
                                   condition : str,
                                   save : str = None,
                                   tittle: str = "Genes_present_in_the_provided_condition",
                                   plot = False):
    """
    Find the genes that comply with the condition on the specific
    category type provided. The info is plotted and the figure and
    csv file with the results are also saved in the provided directory,
    if any.
    It return a list (in the form of an Index object) with the genes
    that comply with the provided conditions.

    Parameters
    ----------
    data_master : pandas.DataFrame
        Data frame containing the information for the presence/absence of the
        genes and the requiered metadata to look for the conditions as columns.
        The rows shall be samples.
    category_type : str
        The name of the column to use for the condition.
    ARGs : list
        The genes to use for the analysis.
    condition : str
        Condition to check on the provided columns.
        E.g. if look genes that appear on only one sampling site.
    save : str, optional
        If a string is provided, it is going to be used as the directory 
        to save the data in.  
        The figures will be stored at the provided directory as ""presence-absence".png".
        A csv file with the information as displayed in the figures will be saved as 
        Genes_present_only_at_one-{category_type}.csv
        default: None
    tittle : str, optional
        Tittle to use when nameing the saved files.
        Default: Genes_present_in_the_provided_condition
    plot : bool, optional
        Whether if you want to have the information plotted in a heatmap.
        Default: False
    Returns
    -------
    pandas.DataFrame
        The genes that comply with the supplied condition.
    """    

    conditional_presence = (data_master.groupby(
                            category_type, 
                            observed=False)[ARGs].max())
    dumi_sums = conditional_presence.sum() ## this is called inside the pd.eval method
    ARGs_condition = np.array(ARGs)[pd.eval(f"dumi_sums {condition}")].tolist()
    ARGs_condition_df = conditional_presence[ARGs_condition].T.sort_values(list(np.unique(data_master[category_type])), ascending=False)

    if not save is None:
        if not os.path.isdir(save):
                os.mkdir(save)
        ARGs_condition_df.to_csv(os.path.join(save,tittle+".csv"))

    if plot:
        utils.plot_presence_absence_table(ARGs_condition_df, 
                                    colors = ["#f0f0f0", "#114b88"],
                                    inches_per_sample = 0.16,
                                    inches_per_column = 1.75,
                                    title=tittle,
                                    save = save)

    return ARGs_condition_df

def analyse_prevalence(data_master, condition : str, 
                       genes : list, fuzzy_clustering : bool = False,
                       fuzzy_metrics = ["MPC","PE","XBI","FS"],
                       random_seed = 11, save : str = None, 
                       tittle : str = "prevalence_analysis",
                       membership_treshold = 0.8):
    """
    This functions automates the analyses of the rpevalence of genes
    per level (e.t. Timepoint level), and carries out the fuzzy 
    (c-means) clustering with the standardised prevalence by level.

    Parameters
    ----------
    data_master : pandas.DataFrame
            Data frame containing the information for the presence/absence of the
            genes and the requiered metadata to look for the conditions as columns.
            The rows shall be samples.
    condition : str
        The category (level) of data at wich the analysis will be perform.
    genes : list
        Genes to be accounted for in the analysis.
    fuzzy_clustering : bool, optional
        Whether to carry out the fuzzy clustering with the standardised
        prevalence data.
    fuzzy_metrics : list, optional
        The metrics to assess the fittness of the clustering.
        Default ["MPC","PE","XBI","FS"]
    random_seed : int, optional
        Random seed for reproducibility, 
        Default 11
    save : str, optional
        Directory to save the results to. If none, the results are not saved. 
        Default None
    tittle : str, optional
        A string that is used to complement the name of some files for the 
        data, if it is saved.
        Default "prevalence_analysis"
    membership_treshold : float, optional
        The treshold to gardcluster the samples (genes) using their membership
        score. This is only used for the figures, it does not affect the clustering
        algorithm, nor anything else. 
        Default 0.8

    Returns
    -------
    If fuzzy_clustering is True, it returns "fuzzy_clustering_results"
    which is a dict containing the main results of the clustering analysis.
    """    

    prevalence = data_master.groupby(condition)[genes].mean().T

    if not save is None:
        if not os.path.isdir(save):
                os.mkdir(save)
        prevalence.to_csv(os.path.join(save,tittle+".csv"))

    if fuzzy_clustering:
        best_naive, smart_picks, fuzzy_clustering_results = fuzzy_clustering_analysis(prevalence, 
                                                                                    genes, 
                                                                                    list(prevalence.columns),
                                                                                    fuzzy_metrics, save,
                                                                                    tittle = f"by_{condition}",
                                                                                    random_seed = random_seed)
         
                 
        dumi_y_label = "Standardised prevalence"
        utils.plot_by_fuzzy_cluster(t_points=list(prevalence.columns), 
                                    data=fuzzy_clustering_results["Data as used"].T, 
                                    c=fuzzy_clustering_results["Number of clusters"], 
                                    membership_treshold=membership_treshold, 
                                    u=fuzzy_clustering_results["Membership scores"], 
                                    cntr=fuzzy_clustering_results["Prototypes"],
                                    title=f"Fuzzy Clustering By {condition}", y_label = dumi_y_label, x_label = condition, 
                                    plot_centroids = True,
                                    save=save)

    else:
        return

    return fuzzy_clustering_results

def fuzzy_clustering_analysis(data, samples, features,
                              fuzzy_metrics : list = ["MPC","PE","XBI","FS"],
                              save : str = None,
                              tittle : str = "analysis",
                              random_seed : int = 11):
    """
    Carries out the fuzzy clustering analysis. It will try with different
    number of centres starting from to and up to the squared-root of the 
    available samples.
    The clustering performances using different number of centres will be 
    assessed by four different metrics:
    -Modified partition coefficient
    -Partition entropy
    -Xie-Beni index
    -Fuzzy silhouette.
    Then the optimal number of centres will be selected using a two-fold criteria.
    The final result on the clustering will be delivered with the selected optimal number
    of centres. The fuzzyfication parameter is selected using either an equation
    proposed in the literature, or a standard value that works usually well with the
    dimensionallity and data exted in these analyses.  

    Parameters
    ----------
    data : pd.DataFrame
        The presence/absence data for the analysed genes. The genes are
        expected as columns and samples as rows.
    samples :list/Index
        Samples to be considered in the clustering analysis
    features : list
        Genes to be considered in the analysis.
    fuzzy_metrics : list, optional
        The metrics that will be used to assess the performances of the 
        clustering algorithm. 
        Default: ["MPC","PE","XBI","FS"]
    save : str, optional
        Directory to save the results, 
        Default None
    tittle : str, optional
        Name to use when saving the files. The name will be complementary to
        standard naming convention to facilitate identifying the files.
        Default : "analysis"
    random_seed : int, optional
        Random seed for reproducibility, 
        Default 11

    Returns
    -------
    best_naive : int
        Optimal number of centres by the naive approach. 
    smart_picks : pandas.Series
        Series with the sorted picks for optimal number of centres
        by the smart approach.
    fuzzy_clustering : dict
        Directory with the main results of the clustering algorithm
        using the optimal number of centres.
    """    
    ##******************************************
    ## clustering using fuzzy c-means
    ## for info about the method, refer to the 
    ## original paper (DOI: 10.1109/FUZZ.2002.1005026)
    ## *****************************************
    ## standardise accross time points (so, per gene)
    dumi_std = np.apply_along_axis(utils.standardisation, 1, data)
    data_std = pd.DataFrame(dumi_std,index=samples,columns=features)
    del dumi_std

    ## skfuzzy expects (features, samples)
    dumi_fuzzy = data_std.values.T
    ## try different number of centers and pick the best
    ## information on the selection of HPs: https://doi.org/10.48550/arXiv.1004.1307
    max_centres = int(np.sqrt(len(samples)))
    centres = range(2,max_centres)
    print("Computing fuzzy c-means with varying number of clusters...\n")
    N,D = len(samples),len(features)
    ## Below equation is suggested in the HPs reference (https://doi.org/10.48550/arXiv.1004.1307), 
    ## for the fuzziﬁcation parameter "m", but it probably won't be 
    ## useful for such a low dimensionallity (e.g., |t_points| = 3)
    ## if the equation leads to an m that is too high for this type of
    ## analyses (m>2), a value of m = 1.8 will be used. This value
    ## was selected by reviewing literature with similar analyses and
    ## some experimenting...
    m = 1 + ((148/N)+22.05)/(np.sqrt(D)) + ((12.33/N)+0.243)*D**(-0.0406*np.emath.log(N)-0.1134)
    if m > 2:
        m = 1.8 
    ## The following methods are used to assess the goodness of
    ## fit of the fuzzy clustering for different number of centres 
    ## and to choose the "optimal" value:
    ## - Modified partition coefficient (MPC): 
    ##      The PC measure is modified to eliminate dependency on c
    ##      by applying a linear transformation. Max is better. 
    ## - Partition Entropy (PE):
    ##      PE is a scalar measure of the amount of fuzziness
    ##      in a given U. Minimum is better.
    ## - Xie–Beni index (XB):
    ##      Smaller values of the Xie-Beni index indicate a 
    ##      better fuzzy clustering model fit.
    ## - Fuzzy silhouette (FS):
    ##      It is a weighted average (by the fuzzy membership scores) 
    ##      of the individual silhouettes. Max is better.
    ##    
    ## Information on each metric can be foudn in the utils script.

    fuzzy_metrics_df = pd.DataFrame([],index = list(centres), 
                                columns = fuzzy_metrics)
    for c in centres:

        cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
                data = dumi_fuzzy, 
                c=c, 
                m = m,
                error=1e-5, 
                maxiter=1000, 
                seed=random_seed)
        pc = utils.partition_coefficient(u)
        assert (np.abs(fpc-pc)<1e-5), "The implemented partition coefficient and the package FPC differ..."
        fuzzy_metrics_df.loc[c,"MPC"] = utils.modified_partition_coefficient(pc, c)
        fuzzy_metrics_df.loc[c,"PE"] = utils.partition_entropy(u)
        fuzzy_metrics_df.loc[c,"XBI"] = utils.xie_beni_idx(dumi_fuzzy, cntr, u, m)
        fuzzy_metrics_df.loc[c,"FS"] = utils.fuzzy_silhouette(u, dumi_fuzzy, alpha=1)

    ## visualise the tested metrics for the different number of centres
    sns.lineplot(data=fuzzy_metrics_df)

    if not save is None:
        if not os.path.isdir(save):
            os.mkdir(save)
        fuzzy_metrics_df.to_csv(os.path.join(save,f"fuzzy_clustering_{tittle}_metrics.csv"))
        plt.savefig(os.path.join(save,f"fuzzy_clustering_{tittle}_metrics.png"), 
                    dpi=300, bbox_inches="tight")
        plt.show()

    ## fiding the best number of centres by the metrics
    best_naive = utils.naive_assessment(fuzzy_metrics_df, 
                                        max_metrics=["MPC","FS"], 
                                        min_metrics=["PE","XBI"],
                                        max_clusters = True)
    smart_picks = utils.smart_assessment(fuzzy_metrics_df, 
                                            minimise=["PE","XBI"])

    if best_naive in list(smart_picks.iloc[:3].index):
        c = int(best_naive)
    else:
        c = int(smart_picks.index[0])
    
    print(f"Computing clusters with best c, c={c}")
    cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
                data = dumi_fuzzy, 
                c=c, 
                m = m,
                error=1e-5, 
                maxiter=1000, 
                seed=random_seed)

    fuzzy_clustering = {
        "Number of clusters" : c,
        "Prototypes" : cntr,
        "Membership scores" : u,
        "Data as used" : dumi_fuzzy
    }
    if not save is None:
        if not os.path.isdir(save):
            os.mkdir(save)
        dumi_clusters = [f"cluster_{cl}" for cl in range(1,c+1)]
        pd.DataFrame(u.T,index=data.index,columns=dumi_clusters).to_csv(os.path.join(save,f"membership_scores_{tittle}.csv"))
        pd.DataFrame(cntr,index = dumi_clusters, columns=data.columns).to_csv(os.path.join(save,f"prototypes_for_fuzzy_clusters_{tittle}.csv"))
        
    return best_naive, smart_picks, fuzzy_clustering













