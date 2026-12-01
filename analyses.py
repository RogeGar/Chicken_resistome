import numpy as np
import pandas as pd
import utils
import skfuzzy as fuzz
import seaborn as sns





def fuzzy_clustering_analysis(data, samples, features,
                              fuzzy_metrics = ["MPC","PE","XBI","FS"],
                              random_seed = 11):

    ##******************************************
    ## clustering using fuzzy c-means
    ## for info about the method, refer to the 
    ## original paper (DOI: 10.1109/FUZZ.2002.1005026)
    ## *****************************************
    ## standardise accross time points (so, per gene)
    dumi_std = np.apply_along_axis(utils.standardisation, 0, data)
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

    ## fiding the best number of centres by the metrics
    best_naive = utils.naive_assessment(fuzzy_metrics_df, 
                                        max_metrics=["MPC","FS"], 
                                        min_metrics=["PE","XBI"],
                                        max_clusters = True)
    smart_picks = utils.smart_assessment(fuzzy_metrics_df, 
                                            minimise=["PE","XBI"])
    
    
    print(f"Computing clusters with best c, c={c}")
    cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
                data = dumi_fuzzy, 
                c=c, 
                m = m,
                error=1e-5, 
                maxiter=1000, 
                seed=random_seed)

    ## treshold for the membership value to count a gene as
    ## part of that cluster
    membership_treshold = 0.75













